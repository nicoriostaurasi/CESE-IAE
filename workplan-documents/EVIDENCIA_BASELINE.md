# Evidencias del TP de IA Embebida

## 1. Modelo de referencia

La evaluación rápida de la ResNet-56 del profesor confirmó **859.492 parámetros**, **125,75 M MACs** y **48 KiB** de pico en `Conv /features/features.1/c2/c2.0/Conv`. La evaluación completa quedó sin archivo de resultado en esa corrida. En una verificación separada del entorno en Windows se reprodujeron **949,0 KiB de .espdl**, **72,06 % float** y **71,83 % int8**, los valores del enunciado.

## 2. Filtro antes de entrenar

| Candidato | MACs por imagen | Pico de activaciones | Resultado |
| --- | ---: | ---: | --- |
| Bronce | 9,67 M | 18 KiB | Pasa |
| Plata | 4,48 M | 18 KiB | Pasa |
| Plata ancha | 5,36 M | 18 KiB | Pasa |
| Oro | 1,00 M | 10 KiB | Pasa |

El evaluador comprobó la interfaz ONNX y las operaciones permitidas. Plata ancha mantiene 24 canales en la primera etapa y amplía las etapas de menor resolución de 32 a 40 y de 48 a 64 canales. Los JSON estáticos están en `referencias/salidas/*_estatico.json`.

## 3. Medición de rendimiento en CPU

Las mediciones de una época incluyen la validación float del entrenador. La duración de la corrida larga incluye las validaciones periódicas.

| Prueba | Equipo | Medición | Pico de RAM |
| --- | --- | --- | ---: |
| Bronce supervisado, una época | Local | 00:00:39 por época | 1.675 MiB |
| Bronce con destilación, una época | Local | 00:05:53 por época | 1.588 MiB |
| Bronce con destilación, una época | Remota | 00:00:53 por época | 1.711 MiB |
| Plata supervisado, cinco épocas | Remota | 00:00:30 en total, 00:00:06 por época | 1.655 MiB |
| Plata ancha con destilación, una época | Local | 00:02:36 por época, proyección de 08:40:00 para 200 | 1.588 MiB |
| Plata ancha con destilación, 200 épocas | Remota | 02:23:00 medidos | — |

La medición local de Bronce con destilación pudo compartir CPU con otra corrida. Los JSON con extensión `.medicion.json` guardan la configuración de cada prueba. Los tiempos proyectados a partir de una sola época son aproximados.

## 4. Comparación en validación

Cada corrida de desarrollo calibra int8 con **512 imágenes** y mide float e int8 sobre las **4.488 restantes** de la partición oficial de validación. El test se reserva para los modelos finales.

| Candidato | Entrenamiento | Float | Int8 | Tamaño .espdl | Tiempo de entrenamiento |
| --- | --- | ---: | ---: | ---: | --- |
| Bronce | Supervisado, 100 épocas | 61,81 % | 61,50 % | 154,9 KiB | 01:26:10 local |
| Bronce | Destilación, 100 épocas | 62,68 % | 61,90 % | 153,6 KiB | 01:08:28 remota |
| **Bronce** | **Destilación, 200 épocas** | **64,46 %** | **63,12 %** | **154,2 KiB** | **02:21:11 remota** |
| Plata | Supervisado, 100 épocas | 56,66 % | 55,68 % | 85,0 KiB | 00:10:02 remota |
| Plata ancha | Supervisado, 100 épocas | 59,51 % | 59,00 % | 120,2 KiB | 00:11:12 remota |
| Plata ancha | Supervisado, 200 épocas | 60,45 % | 59,51 % | 119,6 KiB | 00:28:51 remota |
| **Plata ancha** | **Destilación, 200 épocas** | **61,54 %** | **61,16 %** | **120,2 KiB** | **02:23:00 remota** |

- **Bronce.** La destilación de 100 épocas reprodujo las mismas métricas en ambas PCs. Al pasar a 200 épocas, ganó 1,22 puntos int8. El mejor modelo supera el 63 % en validación por 0,12 puntos y cumple los límites de recursos. El candidato acreditó Bronce en el test oficial.
- **Plata.** Ensanchar la red, aumentar las épocas y destilar aportaron en total 5,48 puntos int8. El candidato de destilación cumple tamaño, MACs y pico de activaciones. Queda a 0,84 puntos del 62 % en validación, con una caída de cuantización de 0,38 puntos. Los ensayos posteriores probaron cambios de temperatura, arquitectura, QAT, MixUp y ecualización. El candidato elegido fue el ajuste supervisado de 20 épocas sobre Plata ancha con T=2, con ecualización en los tres bloques residuales. Dio 62,95 % int8 en validación y acreditó Plata en el test oficial.
- **Oro.** El candidato pasó el filtro estático con 1,00 M MACs y 10 KiB de activaciones. El entrenamiento supervisado de 100 épocas tardó 00:22:39 y alcanzó 52,14 % int8 en validación. El candidato acreditó Oro en el test oficial.

## 5. Resultados oficiales

> [!NOTE]
> Esta sección registra los resultados oficiales de la **Fase 1 / entregas parciales** (modelos en `referencias/salidas/`, ignorados por Git). Fueron **superados por los entregables finales de Fase 2** (`bronce` 63,57 %, `plata` 63,60 %, `oro` 58,80 %), documentados en el [README](../README.md) y en la [comparativa Fase 2 vs. entregas parciales](../entregables_finales/comparativa_fase_2_vs_entregas_parciales.md).

Evaluación en CPU sobre las 10.000 imágenes de test de CIFAR-100. El evaluador confirmó los tres niveles.

| Nivel | Accuracy int8 | Tamaño .espdl | MACs por imagen | Pico de activaciones |
| --- | ---: | ---: | ---: | ---: |
| Bronce | 63,51 % | 154,2 KiB | 9.669.088 | 18 KiB |
| Plata | 62,11 % | 120,2 KiB | 5.361.920 | 18 KiB |
| Oro | 52,34 % | 52,5 KiB | 998.592 | 10 KiB |

- Modelo de Bronce y JSON oficial: `referencias/salidas/bronce_kd_200_remoto.onnx` y `referencias/salidas/bronce_kd_200_remoto.oficial.json`.
- Modelo de Plata y JSON oficial: `referencias/salidas/plata_ancha_t2_ajuste20_eq_b1_b2_b3.onnx` y `referencias/salidas/plata_ancha_t2_ajuste20_eq_b1_b2_b3.oficial.json`.
- Modelo de Oro y JSON oficial: `referencias/salidas/oro_supervisado_100_local.onnx` y `referencias/salidas/oro_supervisado_100_local.oficial.json`.

## Archivos y reproducción

- La mejor corrida Bronce tiene base de nombre `referencias/salidas/bronce_kd_200_remoto`.
- Las cuatro corridas Plata están en `referencias/salidas/plata_remota/`. La mejor tiene base de nombre `plata_ancha_kd_200`.
- Los artefactos locales bajo `salidas/` están ignorados por Git. El resumen en este documento conserva las métricas para compartirlas.
- Para repetir el filtro, el entrenamiento, la validación y las mediciones por equipo, usar `filtrar_candidatos.py`, `experimento.py` y `medir_entrenamiento.py` desde la raíz del repo.

[Plan de trabajo](PLAN_TP.md) · [Enunciado del profesor](../referencias/ENUNCIADO.md)
