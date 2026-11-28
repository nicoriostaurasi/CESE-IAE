# TP final de Inteligencia Artificial Embebida

Proyecto de la Especialización en Sistemas Embebidos (CESE, FIUBA). El objetivo es comprimir clasificadores de CIFAR-100 para un ESP32-S3 sin PSRAM y acreditar los niveles Bronce, Plata y Oro.

La evaluación oficial usa inferencia int8 simulada en CPU y mide la accuracy top-1, el tamaño del modelo ESP-DL, el pico de activaciones y los MACs por imagen. La entrega se prepara a partir de la ResNet-56, el enunciado y el evaluador provistos por la materia.

## Plan de trabajo

El [plan del TP](workplan-documents/PLAN_TP.md) contiene los umbrales de cada nivel, los pasos de trabajo y los criterios para verificar cada etapa.

## Entorno de trabajo

Necesitás Git y Python con el lanzador de Windows (`py`). Desde la raíz del repo, en PowerShell, prepará el entorno una sola vez. Si ya tenés un entorno activo, ejecutá `deactivate` antes de este bloque.

~~~powershell
cd referencias
py -m pip install uv
py -m uv sync --locked --python 3.11
~~~

uv crea `referencias/.venv` e instala las dependencias del profesor con las versiones de `referencias/uv.lock`. Esto incluye PyTorch, torchvision, NumPy, PyArrow, Pillow, tqdm, ONNX, ONNX Script, ONNX Simplifier, ONNX Runtime y esp-ppq.

### Entrar al entorno

En cada terminal nueva, ubicáte en `referencias/`. Si usás **PowerShell**, el equivalente a `source` es:

~~~powershell
. ./.venv/Scripts/Activate.ps1
python --version
~~~

Si usás **Git Bash en Windows**, ejecutá:

~~~bash
source .venv/Scripts/activate
python --version
~~~

Cuando aparece `(tp-cifar100)` o `(.venv)` en la terminal, ya estás dentro del entorno. Ejecutá los scripts con `python`. Para salir, usá `deactivate`. El entorno virtual se llama `.venv`. Un archivo `.env` sólo guarda variables y es opcional para este flujo.

## Ejecutar el baseline

Con el entorno activo en PowerShell y desde `referencias/`:

~~~powershell
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
python evaluar.py baseline_resnet56.onnx --rapido
~~~

La evaluación rápida debe mostrar 125,75 M MACs y 48 KiB de pico de activaciones. Para medir también el tamaño ESP-DL y la accuracy int8, en la misma terminal:

~~~powershell
New-Item -ItemType Directory -Path salidas -Force | Out-Null
python evaluar.py baseline_resnet56.onnx --device cpu --json salidas/baseline.json --espdl salidas/baseline.espdl
~~~

La primera instalación y la primera evaluación completa necesitan Internet para descargar las dependencias y CIFAR-100.

## Estimar la duración de los experimentos

Desde la raíz del repo en Windows, con la PC libre de otros entrenamientos, usá el Python de .venv directamente. Si ya activaste el entorno, también podés ejecutar los mismos comandos con python.

~~~powershell
# Supervisado: cinco épocas y medición de las etapas de evaluación.
.\referencias\.venv\Scripts\python.exe medir_entrenamiento.py bronce --epocas-prueba 5 --epocas-objetivo 100 --bs 128 --medir-etapas

# Destilación: una época para obtener una primera estimación.
.\referencias\.venv\Scripts\python.exe medir_entrenamiento.py bronce --epocas-prueba 1 --epocas-objetivo 100 --bs 128 --teacher referencias/baseline_resnet56.pth
~~~

Reemplazá `bronce` por `plata` u `oro` y usá el mismo batch size que en la corrida larga. El script usa CPU, registra las características del equipo y guarda cada corrida por separado en `referencias/salidas/*.medicion.json`.

El tiempo promedio por época incluye las validaciones float periódicas del entrenador. Cinco épocas representan mejor ese ritmo, porque se valida cada cinco épocas y al final. Con `--medir-etapas` se cronometra también el filtro rápido de un ONNX ya exportado y la cuantización con validación float e int8. El total proyectado suma esos tiempos y el costo observado de preparación y exportación. El test oficial queda reservado para la evaluación final.

## Estado

El proyecto está en la etapa de planificación. El primer hito es verificar el evaluador del profesor y filtrar candidatos por MACs y pico de activaciones antes de entrenar.
