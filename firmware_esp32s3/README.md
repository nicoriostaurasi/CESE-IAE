# Demo de CIFAR-100 en ESP32-S3

El ESP32-S3 sirve una página web, conserva los modelos entregados en flash y ejecuta un modelo a la vez. El navegador adapta la foto a 32 × 32 y envía 3072 bytes RGB. El firmware aplica la normalización del TP y muestra las tres clases con mayor puntaje y la latencia de inferencia.

## Compilar con Docker y flashear por USB

Usá Docker Desktop con contenedores Linux y backend WSL 2. La imagen oficial trae ESP-IDF 5.5.2. La placa necesita al menos 4 MiB de flash y PSRAM. La configuración usa PSRAM octal a 80 MHz. Si tu módulo tiene PSRAM quad, seleccioná el modo correspondiente antes de compilar.

En una copia nueva, copiá `main/wifi_credentials.example.h` a `main/wifi_credentials.h` dentro de `firmware_esp32s3`. Editá `ssid` y `password` con los datos de tu Wi-Fi de 2,4 GHz. Git ignora el archivo local de credenciales.

Desde `firmware_esp32s3`, en PowerShell:

~~~powershell
docker compose run --rm idf
~~~

El build queda en `build-docker`, separado del build nativo. Si cambiás las credenciales o agregás un binario de modelo, volvé a ejecutar el build antes de flashear.

Conectá la placa y ejecutá en PowerShell **como administrador**. El ejemplo usa `2-2`. Confirmá el BUSID de tu placa con `usbipd list`. El paso `bind` se hace una vez por dispositivo.

~~~powershell
usbipd list
usbipd bind --busid 2-2
~~~

Volvé a PowerShell en `firmware_esp32s3` con Docker Desktop abierto. Adjuntá el USB a WSL y comprobá qué dispositivo ve Docker:

~~~powershell
usbipd attach --wsl --busid 2-2
docker compose run --rm idf bash -c 'ls -l /dev/ttyACM* /dev/ttyUSB* 2>/dev/null || true'
~~~

Usá la ruta que apareció. Si la placa se vuelve a enumerar al entrar en modo bootloader, volvé a comprobar el BUSID y la ruta.

~~~powershell
$env:ESPPORT = '/dev/ttyACM0'
docker compose -f compose.yaml -f compose.serial.yaml run --rm idf idf.py -B build-docker -p /dev/esp32 flash monitor
~~~

Salí del monitor con `Ctrl+]`. Para devolver el puerto a Windows, ejecutá `usbipd detach --busid 2-2`.

Si el puerto sigue disponible como COM en Windows y no podés pasarlo a WSL, podés flashear el build de Docker con Python y esptool desde Windows. Reemplazá `COM7` por el puerto de la placa:

~~~powershell
py -m pip install 'esptool>=4,<5'
cd build-docker
py -m esptool --chip esp32s3 --port COM7 --baud 460800 --before default_reset --after hard_reset write_flash '@flash_args'
py -m serial.tools.miniterm COM7 115200
~~~

Conectá la PC o el celular a la misma red Wi-Fi que el ESP32-S3 y abrí **http://cese-iae.local/**. El monitor serie muestra también la IP de la placa.

Los archivos presentes en `models/` se incluyen en el primer flasheo de sus particiones. La copia local ya tiene los binarios verificados de Bronce, Plata y Oro. Los archivos `.espdl` siguen la política del repo y se ignoran en Git. Para preparar otra copia del repo, colocá ahí los tres binarios entregados con los nombres `bronce.espdl`, `plata.espdl` y `oro.espdl`. Si agregás un modelo después del primer build, ejecutá `docker compose run --rm idf idf.py -B build-docker reconfigure build` para incorporarlo al flasheo.

## Usar la web

1. Seleccioná Bronce, Plata u Oro. La selección se guarda al reiniciar. En el primer arranque el firmware prefiere Oro si está disponible.
2. Elegí una imagen y presioná **Clasificar en la placa**. La imagen se procesa en el ESP32-S3. Las clases se muestran con los nombres de CIFAR-100.
3. Para aprovisionar un modelo por Wi-Fi, abrí **Cargar un modelo entregado**, seleccioná su nivel, elegí el archivo `.espdl` oficial y presioná **Cargar .espdl**. Una vez cargado, podés seleccionarlo sin reflashear.

### Variante exacta de cada modelo

| Nivel | Entrega | Bytes del .espdl | SHA-256 esperado |
| --- | --- | ---: | --- |
| Bronce | EXP-02a | 94 528 | 1ef97f60cc4ff49f0be9ea5285a99667d5b327eec3ebe853f5350f2e5b9c397f |
| Plata | EXP-01 | 92 080 | 9f5b91c7e4d8f0fe5e143476922e45f583159c7423ca451f03cbd4dcaa219e2a |
| Oro | EXP-06a | 51 728 | 7adde053693031ad74756b07f95dd5a76b8d07f2b95c703471183cc380174e38 |

Para regenerar el binario de Bronce, usá el ONNX de EXP-02a (SHA-256 que empieza con `268c8a32`). Desde la raíz del repo, ejecutá la cuantización en validación:

~~~powershell
$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
.\referencias\.venv\Scripts\python.exe experimento.py validar entregables_finales/bronce.onnx
Get-FileHash entregables_finales/bronce.espdl
~~~

## Implementación

La interfaz está en `main/web/index.html`, incorporada al firmware. Editar la web requiere recompilar y flashear la aplicación. La selección y la carga de modelos escriben sólo las particiones de datos correspondientes. El servidor recibe el archivo nuevo por bloques, lo verifica en una partición temporal y sólo entonces lo copia al destino. Los pesos permanecen en flash y el firmware libera el modelo anterior al cambiar de nivel.

| Método y ruta | Uso |
| --- | --- |
| GET /api/models | Disponibilidad y modelo activo |
| POST /api/select?model=oro | Seleccionar un modelo |
| POST /api/upload?model=bronce | Recibir los bytes del .espdl oficial |
| POST /api/infer | Recibir 3072 bytes RGB y devolver top 3 y latencia |

Para comprobar la inferencia en placa, usá primero una imagen original de 32 × 32 de CIFAR-100 y compará la clase predicha con ESP-PPQ en CPU. Los tiempos que muestra la web corresponden a la ejecución de ESP-DL y se miden en la placa.
