# Plan de trabajo — TP final de IA Embebida

**Objetivo:** obtener 10 acreditando Bronce, Plata y Oro en el TP de CIFAR-100. La computadora principal es una Windows con Ryzen 5 7530U, 15,4 GiB de RAM y Radeon integrada. El plan parte de los archivos del profesor y contempla entrenar en CPU.

## Criterios de aceptación

| Nivel | Tamaño del modelo .espdl | Pico de activaciones | MACs por imagen | Accuracy top-1 int8 |
| --- | ---: | ---: | ---: | ---: |
| Bronce | ≤ 160 KiB | ≤ 32 KiB | ≤ 30 M | ≥ 63 % |
| Plata | ≤ 128 KiB | ≤ 24 KiB | ≤ 8 M | ≥ 62 % |
| Oro | ≤ 64 KiB | ≤ 16 KiB | ≤ 2 M | ≥ 52 % |

Cada nivel exige las cuatro métricas de su fila. Pueden acreditarse con modelos distintos. El objetivo de nota se alcanza cubriendo las tres filas y completando el informe y la defensa. La placa es opcional y la evaluación oficial se hace en CPU.

## Pasos de trabajo

1. **Verificar el punto de partida.** Usar las dependencias del profesor con Python 3.10 o 3.11. Verificar que la evaluación rápida de la ResNet-56 dé 125,75 M MACs y 48 KiB de activaciones. La referencia completa es 949 KiB de .espdl y 71,83 % de accuracy int8. Guardar versión del entorno, configuración y resultado de referencia.
2. **Filtrar candidatos antes del entrenamiento.** Exportar ONNX float con opset 13, entrada RGB normalizada de forma fija [1, 3, 32, 32] y salida de 100 logits. Ejecutar el evaluador con la opción rápida sobre cada candidato y registrar MACs, pico, capa del pico y operaciones incompatibles. Partir de una red residual angosta para Bronce, una variante con menos bloques para Plata y una red con reducción temprana de resolución y convoluciones separables para Oro. Pasar al entrenamiento sólo candidatos que cumplan el presupuesto de MACs, activaciones y operaciones del nivel objetivo. Medir el tamaño real del .espdl en el paso 4.
3. **Medir cuánto cuesta entrenar en esta PC.** Correr una época de prueba del candidato Bronce, con una semilla registrada y el split oficial. Anotar tiempo por época, batch size y uso de RAM. Usar ese dato para decidir cuántas corridas y épocas caben antes de la entrega. Usar el split de datos.py de 45 000 imágenes de entrenamiento y 5 000 de validación. Guardar checkpoints, configuración e historial de accuracy de validación.
4. **Entrenar y comparar en validación.** Empezar por Bronce con entrenamiento supervisado. Después probar Plata y Oro. Para cada candidato guardar accuracy float e int8 en validación, tamaño del .espdl, tiempo de entrenamiento y semilla. Calibrar con las 512 imágenes de validación que usa el evaluador y medir la accuracy de desarrollo sobre el resto de validación. Si tanto float como int8 quedan bajos, probar mayor capacidad dentro del presupuesto o destilación con el baseline. Si el modelo float alcanza el objetivo y cae mucho al cuantizar, probar activaciones acotadas o QAT. Si excede el tamaño, reducir canales o bloques y volver al paso 2. Elegir candidatos usando validación, con margen sobre el umbral de accuracy. Usar sólo el dataset permitido y el baseline del profesor como pesos externos al entrenamiento propio.
5. **Hacer la evaluación final.** Con los candidatos ya elegidos, correr evaluar.py en CPU sobre las 10 000 imágenes de test y guardar el JSON oficial por modelo. Comprobar que los resultados cubran las tres filas de la tabla. El test se reserva para esta evaluación final. Entregar los ONNX float y conservar los .espdl generados como evidencia.
6. **Preparar la entrega y la defensa.** Incluir los ONNX necesarios para cubrir los tres niveles y el código reproducible de entrenamiento, compresión y exportación. Adjuntar un informe breve con las arquitecturas probadas, resultados, decisiones y conclusiones. Preparar una defensa de unos 10 minutos centrada en qué técnica permitió cumplir cada restricción. Según el enunciado local, la entrega final es el 16 de diciembre a las 23:59 y la defensa es el 17 de diciembre.

## Comandos de referencia en PowerShell

Ejecutar desde la raíz del repo. Sustituir los nombres de ejemplo por los ONNX correspondientes.

~~~powershell
cd referencias
uv sync --locked --python 3.11
$env:PYTHONHASHSEED = '0'
uv run python evaluar.py baseline_resnet56.onnx --rapido
uv run python evaluar.py candidato.onnx --rapido --json candidato_estatico.json
uv run python evaluar.py modelo_final.onnx --device cpu --json modelo_final.json
~~~

## Datos disponibles

Ya están definidos el objetivo, la computadora principal y el punto de partida. Para planificar el tiempo de entrenamiento, el dato pendiente es cuánto tarda una época en CPU. Ese dato se obtiene en el paso 3. El dataset se obtiene con el módulo de datos del profesor.

## Referencias

- [Enunciado](../referencias/ENUNCIADO.md)
- [Reglas del evaluador](../referencias/reglas.json)
- [Evaluador](../referencias/evaluar.py)
- [Split de datos](../referencias/datos.py)
