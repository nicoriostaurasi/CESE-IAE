"""Adaptación del entrenador del profesor con guardado y reanudación."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch
import torch.nn.functional as F

from duraciones import formatear_duracion
from datos import augment, batches, cargar_splits, normalizar
from modelos import CONFIGS, construir, exportar_onnx

SALIDAS = Path(__file__).resolve().parent / "referencias" / "salidas"  # default de --salidas


@torch.no_grad()
def evaluar(modelo, x, y, bs=1000):
    modelo.eval()
    ok = 0
    for xb, yb in batches(x, y, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb.is_cuda):
            ok += (modelo(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", choices=sorted(CONFIGS))
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nombre", default=None, help="nombre de salida (default: el del modelo)")
    ap.add_argument("--salidas", type=Path, default=SALIDAS, help="carpeta de salida")
    ap.add_argument("--checkpoint-cada", type=int, default=5)
    ap.add_argument("--inicializar-desde", type=Path)
    ap.add_argument("--reanudar", action="store_true")
    args = ap.parse_args()
    if min(args.epocas, args.bs, args.checkpoint_cada) < 1:
        ap.error("Épocas, batch y frecuencia de checkpoint deben ser mayores que cero.")

    if not math.isfinite(args.lr) or args.lr <= 0:
        ap.error("--lr debe ser un número finito mayor que cero.")
    if not math.isfinite(args.mixup) or args.mixup < 0:
        ap.error("--mixup debe ser un número finito mayor o igual que cero.")
    if args.inicializar_desde is not None and not args.inicializar_desde.is_file():
        ap.error(f"No se encontró el archivo de pesos: {args.inicializar_desde}.")

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.salidas.mkdir(parents=True, exist_ok=True)
    nombre = args.nombre or args.modelo

    cfg = CONFIGS[args.modelo]
    ruta_checkpoint = args.salidas / f"{nombre}.checkpoint.pth"
    configuracion = {
        "cfg": cfg, "modelo": args.modelo, "epocas": args.epocas, "bs": args.bs,
        "seed": args.seed, "lr": args.lr, "wd": args.wd,
        "alpha": args.alpha, "T": args.T, "dispositivo": dev,
        "teacher_sha256": hashlib.sha256(args.teacher.read_bytes()).hexdigest() if args.teacher else None,
    }
    if args.inicializar_desde is not None:
        configuracion["pesos_iniciales_sha256"] = hashlib.sha256(
            args.inicializar_desde.read_bytes()
        ).hexdigest()
    if args.mixup > 0:
        configuracion["mixup"] = args.mixup
    guardado = None
    if args.reanudar:
        if not ruta_checkpoint.is_file():
            ap.error(f"No existe el checkpoint {ruta_checkpoint}.")
        guardado = torch.load(ruta_checkpoint, map_location="cpu", weights_only=True)
        if guardado["configuracion"] != configuracion:
            ap.error("El checkpoint requiere la configuración original, incluido el total de épocas.")
    elif ruta_checkpoint.exists() or (args.salidas / f"{nombre}.pth").exists():
        ap.error(f"Ya hay resultados para {nombre}. Usá --reanudar o elegí otro --nombre.")

    inicio_preparacion = time.monotonic()
    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    modelo = construir(args.modelo).to(dev).to(memory_format=torch.channels_last)
    if args.inicializar_desde is not None and guardado is None:
        pesos = torch.load(args.inicializar_desde, map_location="cpu", weights_only=True)
        if pesos["cfg"] != cfg:
            ap.error("Los pesos iniciales corresponden a otra arquitectura.")
        modelo.load_state_dict(pesos["state_dict"])
        print(f"[{nombre}] ajuste desde {args.inicializar_desde.name}", flush=True)
    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"[{nombre}] parámetros: {n_params:,}")

    teacher = None
    if args.teacher:
        ck = torch.load(args.teacher, map_location=dev)
        teacher = construir(ck["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        print(f"[{nombre}] KD desde {args.teacher.name} (val {evaluar(teacher, xva, yva):.4f})")

    opt = torch.optim.SGD(modelo.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.wd)
    pasos = args.epocas * ((len(xtr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=pasos,
                                                pct_start=0.05, anneal_strategy="cos",
                                                div_factor=10, final_div_factor=1000)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    mixup = torch.distributions.Beta(args.mixup, args.mixup) if args.mixup > 0 else None
    if mixup is not None:
        print(f"[{nombre}] MixUp activo (beta={args.mixup:g})", flush=True)

    hist, segundos_previos, epoca_guardada = [], 0.0, 0
    if guardado is not None:
        modelo.load_state_dict(guardado["modelo"])
        opt.load_state_dict(guardado["optimizador"])
        sched.load_state_dict(guardado["scheduler"])
        scaler.load_state_dict(guardado["scaler"])
        torch.set_rng_state(guardado["rng_cpu"])
        if dev == "cuda":
            torch.cuda.set_rng_state_all(guardado["rng_cuda"])
        hist = guardado["historia"]
        segundos_previos = guardado["segundos"]
        epoca_guardada = guardado["epoca"]
        print(f"[{nombre}] reanudando desde la época {epoca_guardada + 1}", flush=True)

    preparacion = time.monotonic() - inicio_preparacion
    print(f"[{nombre}] preparación para esta sesión: {formatear_duracion(preparacion)}", flush=True)
    inicio_sesion = time.monotonic()
    t0 = inicio_sesion - segundos_previos
    for ep in range(epoca_guardada + 1, args.epocas + 1):
        inicio_epoca = time.monotonic()
        modelo.train()
        for xb, yb in batches(xtr, ytr, args.bs, shuffle=True):
            xb = augment(xb)
            if mixup is not None:
                proporcion = mixup.sample().item()
                permutacion = torch.randperm(len(xb), device=xb.device)
                xb = xb.lerp(xb[permutacion], 1 - proporcion)
            xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                s = modelo(xb)
                loss = F.cross_entropy(s, yb)
                if mixup is not None:
                    loss_mezclada = F.cross_entropy(s, yb[permutacion])
                    loss = proporcion * loss + (1 - proporcion) * loss_mezclada
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(F.log_softmax(s.float() / args.T, 1), F.softmax(t.float() / args.T, 1),
                                  reduction="batchmean") * args.T ** 2
                    loss = args.alpha * kd + (1 - args.alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        if ep % 5 == 0 or ep == args.epocas:
            acc = evaluar(modelo, xva, yva)
            segundos = round(time.monotonic() - t0)
            duracion = formatear_duracion(segundos)
            hist.append({"epoca": ep, "val": acc, "seg": segundos, "duracion": duracion})
            print(f"[{nombre}] ep {ep:3d}  val {acc:.4f}  ({duracion})", flush=True)

        guardar_checkpoint = ep % args.checkpoint_cada == 0 or ep == args.epocas
        if guardar_checkpoint:
            estado = {
                "configuracion": configuracion,
                "epoca": ep,
                "segundos": time.monotonic() - t0,
                "historia": hist,
                "modelo": modelo.state_dict(),
                "optimizador": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if dev == "cuda" else [],
            }
            # Reemplazar sólo después de escribir el archivo completo.
            temporal = ruta_checkpoint.with_suffix(".tmp")
            torch.save(estado, temporal)
            temporal.replace(ruta_checkpoint)
        ahora = time.monotonic()
        promedio = (ahora - inicio_sesion) / (ep - epoca_guardada)
        restante = promedio * (args.epocas - ep)
        fin_estimado = datetime.now() + timedelta(seconds=restante)
        etiqueta = "checkpoint guardado en época" if guardar_checkpoint else "época"
        print(
            f"[{nombre}] {etiqueta} {ep}/{args.epocas} ({ep / args.epocas:.1%})"
            f" | última época {formatear_duracion(ahora - inicio_epoca)}"
            f" | acumulado {formatear_duracion(ahora - t0)}"
            f" | restante estimado {formatear_duracion(restante)}"
            f" | fin estimado {fin_estimado:%d/%m %H:%M:%S}",
            flush=True,
        )

    inicio_exportacion = time.monotonic()
    entrenamiento = inicio_exportacion - t0
    modelo = modelo.float().to(memory_format=torch.contiguous_format)
    torch.save({"cfg": cfg, "state_dict": modelo.state_dict()}, args.salidas / f"{nombre}.pth")
    exportar_onnx(modelo, args.salidas / f"{nombre}.onnx")
    exportacion = time.monotonic() - inicio_exportacion
    etapas = {
        "preparacion_ultima_sesion": preparacion,
        "entrenamiento_con_validaciones": entrenamiento,
        "exportacion": exportacion,
    }
    (args.salidas / f"{nombre}.log.json").write_text(json.dumps(
        {"modelo": args.modelo, "args": {k: str(v) for k, v in vars(args).items()},
         "parametros": n_params, "val_final": hist[-1]["val"], "historia": hist,
         "tiempos": {
             etapa: {"segundos": valor, "duracion": formatear_duracion(valor)}
             for etapa, valor in etapas.items()
         }}, indent=2), encoding="utf-8")
    print(f"[{nombre}] exportación: {formatear_duracion(exportacion)}")
    print(f"[{nombre}] listo: val final {hist[-1]['val']:.4f}, entrenamiento {formatear_duracion(entrenamiento)}")


if __name__ == "__main__":
    main()
