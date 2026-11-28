# Evidencia de verificación del baseline

Corrida local del 27 de noviembre de 2026 en PowerShell, con el entorno `tp-cifar100` activo. Los comandos se ejecutaron desde `referencias/`.

## Evaluación rápida verificada

~~~text
python evaluar.py baseline_resnet56.onnx --rapido

=== baseline_resnet56.onnx ===
Parámetros:            859,492  (~839.3 KB en int8)
MACs:                  125.75 M
Pico de activaciones:  48.0 KB  (en Conv /features/features.1/c2/c2.0/Conv)
~~~

Los MACs y el pico de activaciones coinciden con el enunciado. El pico de 48,0 KB equivale a 48 KiB según el cálculo del evaluador.

## Evaluación completa pendiente de confirmar

~~~text
python evaluar.py baseline_resnet56.onnx --device cpu --json salidas/baseline.json --espdl salidas/baseline.espdl

=== baseline_resnet56.onnx ===
Parámetros:            859,492  (~839.3 KB en int8)
MACs:                  125.75 M
Pico de activaciones:  48.0 KB  (en Conv /features/features.1/c2/c2.0/Conv)
[datos] descargando CIFAR-100 train ...
[datos] descargando CIFAR-100 test ...
Cuantizando a int8 con esp-ppq y midiendo accuracy en 10000 imágenes de test...
~~~

El registro termina al comenzar la cuantización. Al revisar `referencias/salidas/` no se encontraron el JSON ni el .espdl. Los 949 KiB de tamaño y el 71,83 % de accuracy int8 son los valores esperados del enunciado. Falta medirlos en esta corrida.

Para confirmar el resultado, volver a ejecutar en la misma terminal con el entorno activo:

~~~powershell
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
python evaluar.py baseline_resnet56.onnx --device cpu --verbose --json salidas/baseline.json --espdl salidas/baseline.espdl
$LASTEXITCODE
Get-Content salidas/baseline.json
~~~
