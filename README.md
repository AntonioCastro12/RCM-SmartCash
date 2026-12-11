# RCM SmartCash

Panel local para supervisar una cámara por USB, HTTP/HTTPS o RTSP, detectar personas con YOLO11n, seguir sus trayectorias con ByteTrack y analizar las manos con MediaPipe. Transacciones y Alertas están disponibles como rutas para fases posteriores.

## Arquitectura

| Directorio | Tecnología y responsabilidad |
| --- | --- |
| `frontend/` | Angular 22, TypeScript estricto, componentes standalone, Angular Material, Router, Signals, RxJS y HttpClient. Las pantallas se cargan por ruta. |
| `backend/` | Python 3.12, FastAPI y OpenCV. Un proceso mantiene una captura activa, expone una API REST, transmite MJPEG y publica el estado por WebSocket. |
| `backend/app/camera.py` | Captura OpenCV y publicación del video original y del último fotograma. |
| `backend/app/detector.py` y `detection.py` | Adaptador YOLO11n, una inferencia por fotograma en segundo plano y video procesado. |
| `backend/app/byte_tracker.py`, `tracking.py` y `tracking_api.py` | Asociación ByteTrack, sesión, selección manual, trayectorias, eventos y API. |
| `backend/app/detection_models.py` y `streaming.py` | Configuración validada, mensajes de detección y transmisión MJPEG/WebSocket compartida. |
| `backend/app/hands/` | Detecta landmarks con MediaPipe, propone asociaciones espaciales con continuidad, sigue manos y analiza gestos e interacciones. Sirve una vista MJPEG independiente y la captura manual sincronizada. |
| `backend/app/cash/` | Catálogo de efectivo mexicano, importación multi-formato, aprobación humana, exportación YOLO y reconocimiento experimental local con soporte de modelos personalizados, mosaicos y seguimiento temporal preliminar. |
| `backend/app/ml/` | Auditoría real del dataset, versionado sin fugas, detección de hardware, entrenamiento en proceso independiente (`worker.py`), evaluación, Model Registry local, aprendizaje activo, seguridad y API/WebSocket (`/api/ml/*`). |
| `frontend/src/app/features/ai-lab/` | **Laboratorio de Inteligencia Artificial** en Angular: auditoría, versionado 70/20/10, configuración y progreso de entrenamiento en tiempo real, registro/comparación/rollback de modelos y cola de aprendizaje activo. |

La fuente y la configuración de IA viven en memoria y se restablecen al reiniciar FastAPI. Los FPS de captura y de inferencia miden por separado la cadencia observada en cada servicio en una ventana de aproximadamente dos segundos. El tiempo por fotograma incluye la inferencia, la anotación y la codificación JPEG. La resolución de captura se lee del fotograma de entrada. Los campos sin lecturas aparecen como `—`. Un recuento de cero corresponde a un fotograma procesado sin personas.

## Dataset y reconocimiento de efectivo

### Preparar y revisar imágenes

En **Dataset e Inteligencia Artificial**, registra el origen y el permiso de uso. Elige una partición y, si los conoces, indica la sesión y el ejemplar físico. Usa **Capturar cámara**, **Importar imagen** o **Importar ZIP**. El importador admite YOLO, COCO, Pascal VOC y carpetas clasificadas. Para nombres de clases ambiguos en un ZIP, proporciona el mapa JSON entre la etiqueta de origen y el identificador del catálogo. Las imágenes clasificadas por carpeta reciben una caja provisional de imagen completa.

Dibuja cada caja sobre la imagen en el editor. Puedes redibujar una caja seleccionada, cambiar la denominación y la cara y señalar doblez, oclusión o superposición. **Guardar revisión** mantiene la muestra pendiente. **Aprobar para dataset** la habilita para exportación si todas sus cajas tienen clases conocidas. Se pueden aprobar fotogramas vacíos deliberadamente como negativos. **Usar anotación aprobada como referencia** genera el recorte de una cara completa ya validada. **Rechazar imagen** la retira de la galería y exportación y la mueve a `rejected/`.

`datasets/cash/` conserva el catálogo, el registro de fuentes, PNG originales sin anotaciones, metadatos JSON y la estructura YOLO en `images/` y `labels/`. Las cajas se guardan separadas en píxeles de la imagen original. El importador detecta duplicados por píxeles tras decodificar y evita mezclar un mismo origen, sesión o ejemplar entre particiones. Etiqueta las fotos derivadas de una misma escena con los mismos identificadores para evitar fugas; cambios de compresión o recorte pueden producir píxeles distintos. El armazón de directorios se crea cuando consultas el catálogo o invocas un script. Puedes especificar otro directorio con `RCM_CASH_DATASET_DIR`.

Los 14 archivos propios aportados en el chat se registraron en el dataset local como pendientes, con cajas y caras iniciales para revisión. Cubren un archivo por clase para $20, $50, $100, $200, $500 y $1,000 en billetes, y 10¢, 20¢, 50¢, $1, $2, $5, $10 y $20 en moneda. El collage de $20 cuenta como un archivo, independientemente del número de vistas. Queda pendiente la imagen de 5¢ y la revisión de los recortes parciales. El origen y permiso se registraron según la confirmación del usuario para este dataset local.

### Fuentes y licencias

Banco de México se usa para el catálogo y las dimensiones verificadas, con enlaces a fichas de ambas caras. Para imágenes, Banxico remite al procedimiento de autorización de reproducción. El registro de fuentes diferencia una licencia publicada por el titular de la plataforma de los permisos sobre las imágenes y de la disponibilidad de pesos locales. [Catálogo oficial](https://www.banxico.org.mx/banknotes-and-coins/currently-banknotes-and-coins.html) · [Condiciones de reproducción](https://www.banxico.org.mx/marco-normativo/reproduccion-billetes-monedas.html).

| Fuente | Qué se verificó |
| --- | --- |
| Roboflow, Billetes Mexicanos v1 | La ficha declara 345 imágenes y CC BY 4.0. No se comprobó procedencia de todas las reproducciones. [Ficha](https://universe.roboflow.com/deforestarion-index-neurons-and-neural-networks/billetes-mexicanos/dataset/1) |
| Roboflow, mexico-pesos y BilletesMXN | El primero declara Public Domain y tiene clases genéricas billete y moneda. BilletesMXN presenta un modelo por API en tres denominaciones. No se verificaron permisos y pesos locales apropiados para RCM. [mexico-pesos](https://universe.roboflow.com/diegog0477/mexico-pesos-arxnn) · [BilletesMXN](https://universe.roboflow.com/ivonneg/billetesmxn) |
| GitHub, Microsoft BankNote-Net | Tiene embeddings de MXN bajo CDLA-Permissive-2.0 y un encoder Keras. No es un dataset de cajas e imágenes ni modelo YOLO. [Repositorio](https://github.com/microsoft/banknote-net#license-for-dataset-and-model) |
| Hugging Face, OmniVTG | Contiene un video con billetes mexicanos, identificado en anotaciones temporales. No se verificaron derechos de los videos ni dispone de cajas por denominación para este uso. [Dataset](https://huggingface.co/datasets/zhengmh/OmniVTG-Dataset) |
| Kaggle y bibliografía académica | Se encontró un estudio de reconocimiento de billetes mexicanos por color y textura. La búsqueda no confirmó un dataset descargable con procedencia y permiso comercial suficientes para importarlo. [Estudio](https://www.sciencedirect.com/science/article/abs/pii/S0957417412003958) |

El registro precargado deja bloqueadas las descargas monetarias automáticas. Una entrada que autorices más adelante necesita `import: authorized_auto`, evidencia del permiso, URL HTTPS, licencia y SHA-256 del ZIP. El script comprueba esa huella. Para archivos locales con permisos confirmados, desde `backend`:

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap_dataset.py --input 'C:\ruta\dataset.zip' --source 'Origen verificado' --license 'Permiso documentado' --permit-confirmed
```

### Reconocimiento experimental y entrenamiento

En **Cámaras**, activa **Reconocimiento experimental de efectivo**. Analiza el fotograma completo y, si MediaPipe entregó un resultado sincronizado, también regiones cercanas a manos. La cercanía se indica como una asociación visual; ante varias manos o una asociación previa dudosa se marca incierta. El motor propone regiones a partir de bordes, forma y textura, sugiere coincidencias ORB con validación geométrica y usa OCR contextual como evidencia adicional. El puntaje de ORB es heurístico y las puntuaciones del modelo carecen de calibración. Las siluetas circulares y rectangulares pueden pertenecer a otros objetos. Una región cortada o con piezas superpuestas puede marcarse `OCCLUDED`; la forma aparente carece de información sobre piezas completamente ocultas. El sistema utiliza cajas para piezas visibles. La segmentación de instancias y la identificación fiable de abanicos y pilas siguen pendientes.

**Capturar para revisión** conserva el mismo fotograma y copia sus predicciones a una muestra pendiente. Solo escribe al confirmar permiso y pulsar el botón. Puedes corregir la denominación, cara o caja antes de aprobar. Las aprobaciones no cambian los pesos activos.

El OCR usa Tesseract local. En esta instalación se añadió tesserocr **2.13.0** y el archivo de idioma `eng.traineddata`. En otra instalación, desde `backend`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cash.txt
New-Item -ItemType Directory -Force models/tessdata
Invoke-WebRequest 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata' -OutFile 'models/tessdata/eng.traineddata'
```

tesserocr se publica bajo MIT y Tesseract y tessdata_fast bajo Apache-2.0. [tesserocr](https://pypi.org/project/tesserocr/) · [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast).

Valida cobertura sin empezar a entrenar. Cada clase elegible necesita cinco imágenes aprobadas en entrenamiento y una imagen independiente en validación y prueba, como umbral mínimo de ejecución. Para evaluar capacidad real, recopila muchos más ejemplares y sesiones:

```powershell
.\.venv\Scripts\python.exe scripts/train_cash_model.py
# Cuando autorices el entrenamiento y el dataset tenga las particiones necesarias:
.\.venv\Scripts\python.exe scripts/train_cash_model.py --train --epochs 25 --batch 8 --imgsz 512 --patience 6
```

El script usa pesos YOLO11n locales como base, conserva checkpoints, evalúa el conjunto de prueba, genera matriz de confusión, precisión, recall y mAP por denominación y global. Agrega `--onnx` para exportación. `--augment --permit-transform` genera variantes solo en entrenamiento cuando verificaste permiso para modificar la imagen; las cajas se reproyectan. **No hay un modelo monetario entrenado ni descargado en esta entrega.** Para activar una versión, crea manualmente `models/cash/active.json` con `weights` relativo a esa carpeta, `version`, `sha256`, `source`, `license`, `authorized: true` y `trained_classes`. Usa solo pesos locales de confianza.

### Verificación de la fase 5

- La prueba de OCR sobre los 20 recuadros iniciales de las fotos propias produjo 3 candidatos concordantes ($20 anverso, $50 reverso y $200 anverso) y 17 recuadros sin evidencia suficiente. Se evaluaron los recuadros propuestos, algunas caras en más de una orientación, sin guardar nuevas imágenes. Esto mide la etapa de OCR sobre esas fotos y no la precisión de un detector completo.
- Chrome verificó el flujo con formas geométricas en un dataset aislado: importación, trazado, aprobación, uso de referencia, exportación YOLO y captura para revisión. Durante una prueba con video autorizado de peatones, en CPU y con los módulos activos, efectivo produjo 3.0 FPS y tardó 38.3 ms en un fotograma; manos registró 6.8 FPS. El video no valida denominaciones reales.
- El validador informó cero clases elegibles. Las fotos pendientes todavía no conforman conjuntos independientes de entrenamiento, validación y prueba. La fase carece de métricas de entrenamiento o exactitud por denominación.

## Ejecutar en Windows

Se verificó con Node.js 24.21.0, npm 11.19.0 y Python 3.12.16. Abre dos terminales de PowerShell. En la primera:

```powershell
Set-Location 'C:\Users\antonio.castro\Documents\Desarrollo\RCM-SmartCash\backend'
if (-not (Test-Path '.\.venv\Scripts\python.exe')) {
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
}
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

La instalación preparada en esta carpeta ya incluye `backend/.venv` y un intérprete local en `backend/.python`. En una instalación nueva, si Windows no encuentra `py`, instala Python 3.12 (por ejemplo, con `winget install --exact --id Python.Python.3.12`) y abre una terminal nueva.

En la segunda terminal:

```powershell
Set-Location 'C:\Users\antonio.castro\Documents\Desarrollo\RCM-SmartCash\frontend'
npm.cmd ci
npm.cmd start -- --host 127.0.0.1
```

Abre [Cámaras](http://127.0.0.1:4200/camaras). El proxy envía `/api/**` a FastAPI en el puerto 8000, incluido WebSocket. Ejecuta una instancia de FastAPI con un solo proceso para compartir el estado de captura entre todas las solicitudes.

Cuando actualices los archivos Python en desarrollo, reinicia FastAPI para que Angular vea las rutas nuevas. Opcionalmente puedes añadir `--reload --reload-dir app` al comando de Uvicorn; cada recarga vuelve a inicializar la cámara y la configuración en memoria.

### Instalar YOLO11n en una instalación nueva

Desde `backend`, instala PyTorch y torchvision. Para una máquina sin NVIDIA compatible:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
New-Item -ItemType Directory -Force models
Invoke-WebRequest 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt' -OutFile 'models/yolo11n.pt'
```

Para NVIDIA selecciona el comando para Windows y tu versión de CUDA en el [instalador oficial de PyTorch](https://pytorch.org/get-started/locally/). El backend elige CUDA cuando PyTorch la detecta y usa CPU cuando CUDA no está disponible. Si falla la ejecución en CUDA, reintenta una vez en CPU. Los pesos se cargan localmente la primera vez que hay video con la IA activa. La captura y el video original siguen disponibles si la IA falla.

En **Cámaras**, conecta la fuente, activa **Activar IA** y usa **Original** o **Procesado** para alternar las vistas. El video procesado muestra un recuadro y el porcentaje de confianza para cada persona. El umbral predeterminado es 35 % y la resolución de inferencia es 416 px. Para personas lejanas puedes subirla a 640 px desde el panel. El trabajador procesa el fotograma más reciente y descarta los intermedios si la captura es más rápida.

### Seguimiento y selección del empleado

1. Con la IA activa, activa **Activar seguimiento**. En **Procesado** las personas seguidas aparecen con un recuadro azul, su ID y su confianza.
2. Selecciona al empleado con un clic dentro de su recuadro o mediante **Personas activas**. Su recuadro cambia a verde. Si hay recuadros superpuestos, usa la lista para elegir el ID correspondiente.
3. Usa **Mostrar trayectorias** para alternar el dibujo y **Tiempo de recuperación** para ajustar el máximo, entre 0.2 y 10 segundos. La ventana predeterminada es 1.5 s. **Cancelar selección** limpia la referencia. **Reiniciar seguimiento** termina la sesión y genera una nueva al recibir video.
4. Una oclusión breve puede recuperar el mismo ID. Si la trayectoria termina, vuelve a seleccionar al empleado. Las pérdidas de señal y cambios de fuente también terminan la sesión. Cuando el video regresa, empieza una sesión nueva.

El ID es local y temporal. En cruces, oclusiones o mala visibilidad, ByteTrack puede perder una trayectoria o asociarla de forma incorrecta, incluso dentro de la ventana configurada. Comprueba visualmente que el recuadro verde siga a la persona deseada. La comparación usa movimiento y cajas, y la fase no incluye biometría ni seguimiento entre cámaras.

ByteTrack recibe las detecciones de la misma inferencia de YOLO. Usa su propio umbral mínimo para admitir observaciones de baja confianza, mientras la métrica de detección mantiene el umbral de IA. Los FPS de seguimiento miden la cadencia de cuadros procesados y **YOLO + ByteTrack** mide el tiempo desde el inicio de la inferencia hasta el resultado del tracker, antes de codificar MJPEG. Los tiempos de permanencia suman intervalos consecutivos en los que el ID estuvo visible. La interfaz retiene los últimos 60 eventos y muestra los últimos 8. El servidor guarda hasta 24 centros por trayectoria y 120 eventos de seguimiento en memoria.

Edita `backend/config/bytetrack.yaml` para ajustar umbrales de asociación, inicio y confianza, el uso de confianza en la distancia y el máximo de fotogramas perdidos de ByteTrack. Reinicia el seguimiento para aplicar cambios. La ventana de recuperación en segundos aplica un límite adicional al de fotogramas. `TrackingReference` combina `camera_id`, `tracking_session_id` y `track_id`. Es la clave para que las siguientes fases asocien observaciones de manos, billetes, monedas y objetos, así como eventos de entrega o recepción, transacciones y evidencias de video.

### Licencia de Ultralytics

Ultralytics ofrece YOLO11 bajo AGPL-3.0 y licencia Enterprise. Según Ultralytics, integrar su código o sus modelos en un producto comercial cerrado, incluidas aplicaciones de red, requiere una licencia Enterprise o derechos equivalentes acordados con el proveedor. La vía AGPL implica obligaciones sobre el código fuente correspondiente, incluidas las aplicables al acceso por red. Antes de distribuir o desplegar RCM SmartCash comercialmente, revisa el alcance de la licencia y las condiciones contractuales para el modelo y el software. [Política de licencias de Ultralytics](https://www.ultralytics.com/license) · [Licencia de YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Texto AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html)

### Instalar MediaPipe en una instalación nueva

Tras instalar PyTorch y los pesos de YOLO, ejecuta desde `backend`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-hands.txt
.\.venv\Scripts\python.exe -m pip install --no-deps mediapipe==0.10.35
New-Item -ItemType Directory -Force models
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile 'models/hand_landmarker.task'
```

La instalación usa `--no-deps` para conservar un solo paquete que implemente `cv2`. El metadato de MediaPipe declara `opencv-contrib-python`, mientras que Ultralytics instala `opencv-python`. La detección de manos verificada aquí usa las operaciones disponibles en OpenCV 4.14 y los demás requisitos están en el manifiesto. `pip check` puede señalar la ausencia declarada de OpenCV contrib.

El paquete MediaPipe es Apache-2.0. El modelo oficial Hand Landmarker float16 v1 se descarga por separado. El equipo de MediaPipe indica que sus modelos se publican bajo Apache-2.0. Conserva la atribución y revisa los avisos de terceros del paquete antes de redistribuirlo. La licencia de YOLO sigue aplicando. [Licencia de MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) · [Publicación oficial de Hand Landmarker](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/web/vision/README.md) · [Aclaración del equipo sobre los modelos](https://github.com/google-ai-edge/mediapipe-samples/issues/407).

Según los metadatos de los paquetes instalados, absl-py 2.5.1 y FlatBuffers 25.12.19 usan Apache-2.0, sounddevice 0.5.6 usa MIT, CFFI 2.1.1 usa MIT-0 y pycparser 3.12 usa BSD-3-Clause.

### Manos, gestos e interacciones candidatas

1. Conecta una fuente y usa **Activar detección de manos**. Para probar una mano de cerca puedes dejar la IA de personas apagada. Para asociar manos a personas, activa **IA** y **Seguimiento** y selecciona al empleado desde **Procesado** o desde la lista.
2. Ajusta la frecuencia y los umbrales si hace falta. El modo híbrido prioriza regiones ampliadas del empleado y personas cercanas. Si obtiene menos de dos manos, intenta el fotograma completo. También están los modos **Regiones** y **Fotograma completo**. Configura rotación o corrección de espejo si la entrada lo requiere. Los resultados se proyectan al fotograma original.
3. Observa las cajas, IDs, landmarks, trayectorias y gestos. Una caja naranja indica asociación incierta. Los IDs de mano son temporales. La lateralidad se muestra cuando supera su umbral, y los puntajes de asociación y gesto son heurísticos. MediaPipe expone la confianza de lateralidad en este flujo.
4. Los indicadores de agarre, liberación, repetición y contacto describen candidatos experimentales. La proximidad de manos en una imagen 2D puede deberse a la perspectiva. Para evaluar esta fase, usa buena iluminación, manos que ocupen suficientes píxeles, cámaras estables y grabaciones autorizadas.

El trabajador de manos lee el último fotograma de la cámara cuando la IA de personas está apagada. Cuando está encendida usa el último par de fotograma y resultado de seguimiento. MediaPipe usa su seguimiento temporal interno para el fotograma completo y detección por imagen para las regiones dinámicas. El modo híbrido sin seguimiento de personas está optimizado para hasta dos manos; el modo **Fotograma completo** admite hasta seis. La vista **Manos** publica fotogramas anotados hasta 960 px en su lado largo y muestra los FPS realmente producidos. Las coordenadas del API y las muestras manuales conservan la resolución original. El tiempo de inferencia comprende la preparación y evaluación de las regiones en MediaPipe, antes del dibujo. Una ventana de recuperación admite oclusiones breves cuando la evidencia lo permite; los cruces o regiones pequeñas pueden causar pérdidas o asociaciones inciertas.

### Recopilación manual y futuro dataset de billetes

**Guardar fotograma y recortes** escribe una muestra sincronizada con manos activas. El PNG original va a `datasets/hands/raw/`, los recortes a `datasets/hands/crops/` y el JSON a `datasets/hands/metadata/`. El enlace de descarga exporta ese JSON. La captura se escribe solo al pulsar el botón. Para usar otra ubicación local, configura `RCM_HANDS_DATASET_DIR` antes de arrancar FastAPI.

Para preparar el dataset de billetes mexicanos, captura sesiones autorizadas con diferentes denominaciones, caras, orientaciones, iluminación y grados de oclusión. Incluye negativos como manos vacías, recibos y objetos de tamaño similar. Anota los billetes en el fotograma de origen y deja ambigüedades como etiquetas inciertas para revisión. Usa los recortes como apoyo, ya que el billete puede sobresalir de la caja de la mano. Separa entrenamiento, validación y prueba por sesión y ejemplar para evitar que fotogramas vecinos o el mismo billete aparezcan en varios conjuntos. Mantén las imágenes y metadatos locales con acceso limitado.

## Conectar Android con IP Webcam

1. Conecta el teléfono y la computadora a la misma red local. En IP Webcam, inicia el servidor y anota la dirección y el puerto que muestra.
2. Elige **HTTP / HTTPS** en **Cámaras**. Prueba `http://172.16.156.246:8080/video` si coincide con la dirección que muestra IP Webcam. Si cambió, usa la dirección y puerto actuales con `/video`.
3. Pulsa **Conectar**. La vista y la resolución aparecen al recibir el primer fotograma. La cadencia medida tarda unos segundos en aparecer.
4. Si se pierde la señal, el estado cambia a **Reconectando**. FastAPI vuelve a intentar la conexión aproximadamente dos segundos después de detectar cada fallo. **Desconectar** cancela los reintentos y oculta la vista.
5. Si la conexión falla, comprueba desde la PC que la URL `/video` sea accesible, que IP Webcam siga ejecutándose y que el Wi-Fi permita la comunicación entre dispositivos.
6. Activa la IA y el seguimiento. Haz que dos personas caminen frente al celular, selecciona al empleado y verifica su ID y recuadro verde. Prueba una oclusión breve, otra que supere la ventana y una desconexión de IP Webcam. Tras una pérdida definitiva, comprueba que el panel pida una nueva selección.
7. Usa **Activar detección de manos**. Prueba una mano, dos manos y una mano extendida fuera de la caja corporal. Abre y cierra la mano, haz una pinza y acerca y separa las manos del empleado y la otra persona. Cruza las manos en la imagen para comprobar que las asociaciones dudosas se indiquen como inciertas. Usa el botón de captura para guardar una muestra de prueba autorizada.

Para USB, selecciona el índice de la cámara, empezando normalmente en `0`. Para RTSP, usa la URL de video del dispositivo, incluida su ruta.

## API

| Método | Ruta | Resultado |
| --- | --- | --- |
| GET | `/api/camera/status` | Estado, tipo de fuente, resolución, FPS medidos y último error. |
| POST | `/api/camera/connect` | Configura o reemplaza la fuente activa. Recibe `{"kind":"usb","source":0}` o un `source` de texto para `http` o `rtsp`. |
| POST | `/api/camera/disconnect` | Cancela la captura y los reintentos. |
| GET | `/api/camera/stream` | Transmisión MJPEG. Devuelve 409 cuando no hay una fuente solicitada. |
| WebSocket | `/api/camera/ws` | Emite el estado actual al conectar y publica los cambios en JSON. |
| GET | `/api/detection/status` | Estado, configuración, dispositivo, recuento, cajas y métricas de la última inferencia. |
| PUT | `/api/detection/settings` | Configura `enabled`, `confidence` (entre 0.05 y 0.95) e `image_size` (320, 416, 512, 640, 768 o 960). |
| GET | `/api/detection/stream` | MJPEG anotado. |
| WebSocket | `/api/detection/ws` | Envía el estado inicial y las últimas lecturas disponibles. Las cajas usan coordenadas en píxeles del fotograma original y las fechas se envían en UTC. |
| GET | `/api/tracking/status` | Estado y métricas de seguimiento, trayectorias y empleado seleccionado. |
| PUT | `/api/tracking/settings` | Configura `enabled`, `show_trails` y `recovery_seconds`. |
| PUT / DELETE | `/api/tracking/employee` | Selecciona con una referencia completa de cámara, sesión e ID activos o cancela la selección. |
| POST | `/api/tracking/reset` | Termina la sesión y elimina el tracker de esa fuente. |
| WebSocket | `/api/tracking/ws` | Emite el estado y los eventos nuevos hasta cinco veces por segundo. Cada evento tiene UUID, fecha UTC, trayectoria, caja, confianza y estado. |
| GET / PUT | `/api/hands/status` / `/api/hands/settings` | Consulta estado, mediciones y resultados, o modifica las opciones de MediaPipe. |
| GET | `/api/hands/stream` | MJPEG anotado del mismo fotograma procesado por MediaPipe. |
| POST / GET | `/api/hands/samples` / `/api/hands/samples/{id}/metadata` | Guarda una muestra manual con `{"confirmed":true}` y descarga su JSON. |
| WebSocket | `/api/hands/ws` | Emite el estado y transiciones hasta cinco veces por segundo. Los landmarks de las actualizaciones periódicas van en la instantánea, sin duplicarlos en cada evento. |

[Documentación interactiva de FastAPI](http://127.0.0.1:8000/docs)

## Pruebas

```powershell
# Desde backend
.\.venv\Scripts\python.exe -m pytest -q

# Desde frontend
npm.cmd test -- --watch=false
npm.cmd run build
```

Para probar con un archivo autorizado, abre otra terminal en `backend` y ejecuta:

```powershell
.\.venv\Scripts\python.exe tests/replay_video.py 'C:\ruta\video-autorizado.webm'
```

En Cámaras selecciona HTTP y conecta `http://127.0.0.1:8081/video`. El archivo de integración fue [People waiting to cross the street, de Amada44](https://commons.wikimedia.org/wiki/File:People_waiting_to_cross_the_street.webm), con licencia [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). El archivo se mantiene fuera del proyecto.

### Resultado de la fase 3

- Pasaron 15 pruebas de backend y 13 de Angular. La compilación de producción de Angular terminó correctamente.
- Con el video autorizado, Chrome mostró IDs y trayectorias simultáneas, selección por video y lista, cambios de color, eventos, reinicio y reconexión. Una muestra en CPU registró 13 trayectorias activas, 9.0 FPS de seguimiento y 74.2 ms de YOLO + ByteTrack en ese fotograma.
- En una secuencia con dos cortes de visibilidad sobre el empleado seleccionado, se registraron dos pérdidas, una recuperación con el mismo ID y una finalización. Hubo cero cambios de ID durante esa recuperación y cero reasignaciones del empleado después de finalizar. El clip carece de etiquetas de identidad, por lo que estas cifras describen la secuencia controlada y no estiman los cambios de ID de toda la escena.
- La URL de IP Webcam indicada no devolvió video desde la PC durante la comprobación. La prueba física y la validación en GPU CUDA quedan pendientes.
- Se instaló `lap 0.5.14` para las asociaciones de ByteTrack. Se reutilizaron `Ultralytics 8.4.234`, `PyYAML` y el entorno PyTorch de la fase anterior.

### Resultado de la fase 4

- Pasaron 21 pruebas de backend y 14 de Angular. La compilación de producción terminó correctamente.
- Con YOLO11n, ByteTrack y MediaPipe activos en CPU, una muestra del video de Wikimedia registró 10 personas en seguimiento, 5.1 FPS de ByteTrack y 5.0 FPS de MediaPipe. El procesamiento de MediaPipe para uno de esos fotogramas tardó 198.2 ms. Las mediciones corresponden a ese equipo y esa escena.
- Con la imagen de prueba oficial de MediaPipe se detectaron dos manos y 21 landmarks por mano. Al cubrir una se detectó una sola mano, y al retirar la máscara se detectaron las dos. Chrome mostró el MJPEG, recibió eventos, cambió los controles de visualización y descargó el JSON tras pulsar guardar. El PNG guardado coincidió con el fotograma de la fuente decodificado por OpenCV. El directorio de prueba se mantuvo fuera del proyecto. [Prueba oficial que usa `right_hands.jpg`](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarks_detector_graph_test.cc).
- Las asociaciones ambiguas, las oclusiones con IDs, los gestos y los cambios de estado de posibles interacciones se comprobaron con secuencias controladas de landmarks. La cámara Android no devolvió video desde la PC. Falta validar esas asociaciones y gestos en el establecimiento.
