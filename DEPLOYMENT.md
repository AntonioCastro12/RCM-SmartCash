# Despliegue de RCM SmartCash (Piloto Comercial y Estación de Entrenamiento)

Guía de despliegue para operar **RCM SmartCash** en un establecimiento comercial piloto (`PILOT_MODE`) y en una estación dedicada de entrenamiento (`TRAINING_MODE`), priorizando hardware convencional sin GPU dedicada.

## 1. Modos de operación

| Modo | Variable / Configuración | Capacidades habilitadas | Restricciones |
| --- | --- | --- | --- |
| `PILOT_MODE` | `RCM_OPERATION_MODE=PILOT_MODE` | Inferencia en tiempo real, captura autorizada de muestras, cola de aprendizaje activo, correcciones manuales, exportación de paquete piloto ZIP, importación y activación de modelos aprobados. | Bloquea el inicio de entrenamientos (`403`) para no interrumpir la supervisión durante horario laboral. Sin decisiones financieras automáticas. |
| `TRAINING_MODE` | `RCM_OPERATION_MODE=TRAINING_MODE` | Administración y auditoría del dataset, versionado 70/20/10, entrenamiento fuera de proceso, evaluación en conjunto de prueba, exportación ONNX/OpenVINO/TensorRT y versionado. | Requiere autorización explícita por trabajo; nunca activa modelos automáticamente. |

El modo también puede cambiarse por un administrador desde **Laboratorio de Inteligencia Artificial** o `PUT /api/ml/mode`.

## 2. Seguridad y variables de entorno

Configura las variables antes de iniciar FastAPI en producción o piloto:

```powershell
$env:RCM_OPERATION_MODE = "PILOT_MODE"
$env:RCM_ML_TOKEN = "<token-largo-aleatorio-para-api-ml>"
$env:RCM_ADMIN_TOKEN = "<token-largo-aleatorio-solo-administradores>"
$env:RCM_RETENTION_DAYS = "30"
```

- `X-RCM-Token`: requerido en `/api/ml/*` cuando `RCM_ML_TOKEN` está definido.
- `X-RCM-Admin-Token`: requerido para cambiar modo, activar modelos, hacer rollback, importar datasets o importar modelos externos cuando `RCM_ADMIN_TOKEN` está definido.
- Todos los archivos ZIP se validan contra *path traversal* y *zip bombs* (máx. 5,000 entradas / 512 MB descomprimidos).
- Los modelos cargados en `CashRecognitionService` exigen verificación SHA-256, procedencia, licencia y bandera `authorized: true`.
- Registro de auditoría en `models/cash/audit.jsonl`.

## 3. Despliegue en el negocio piloto (Windows, sin GPU dedicada)

1. Instala Python 3.12 y Node.js 24+.
2. En `backend/`:
   ```powershell
   Set-Location 'C:\Users\antonio.castro\Documents\Desarrollo\RCM-SmartCash\backend'
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ai.txt -r requirements-hands.txt -r requirements-cash.txt
   .\.venv\Scripts\python.exe -m pip install --no-deps mediapipe==0.10.35
   ```
3. Inicia FastAPI en un solo proceso (`PILOT_MODE`):
   ```powershell
   $env:RCM_OPERATION_MODE = "PILOT_MODE"
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
4. Compila el frontend de producción en `frontend/`:
   ```powershell
   Set-Location 'C:\Users\antonio.castro\Documents\Desarrollo\RCM-SmartCash\frontend'
   npm.cmd ci
   npm.cmd run build
   ```
   Sirve `frontend/dist/rcm-smartcash/browser` detrás de un servidor web local (Nginx/Caddy/IIS) con proxy inverso de `/api/**` (HTTP y WebSocket) hacia `http://127.0.0.1:8000`, o usa `npm.cmd start -- --host 127.0.0.1` en pruebas locales controladas.

## 4. Instalación y Rollback de modelos entrenados externamente

El negocio piloto **no necesita entrenar modelos localmente**:

1. En la estación de entrenamiento, exporta o empaqueta el modelo validado en un ZIP con:
   - `manifest.json` (`version`, `license`, `source`, `sha256`, `supported_classes`, `weights_filename`, `metrics`).
   - El archivo de pesos (`.pt` o `.onnx`, recomendado `.onnx` / OpenVINO en CPU).
2. En el negocio piloto, abre **Laboratorio de Inteligencia Artificial → Registro de Modelos → Importar modelo externo (ZIP)**.
3. El modelo entra en estado `CANDIDATE` (nunca se activa automáticamente).
4. Un administrador revisa las métricas y pulsa **Aprobar** y luego **Activar**.
5. Si el modelo presenta degradación en cámara, pulsa **Rollback a versión anterior** (`POST /api/ml/models/rollback`) para restaurar inmediatamente la versión previa archivada.

## 5. Flujo de mejora continua desde el negocio piloto

1. Durante la operación en `PILOT_MODE`, activa **Cola de aprendizaje activo** en **Cámaras** (solo captura muestras diversas con baja confianza, discrepancia modelo/OCR u objetos desconocidos, con filtro perceptual y cooldown para evitar fotogramas repetidos).
2. Revisa, corrige denominaciones/recuadros y aprueba manualmente las muestras autorizadas en **Laboratorio IA → Aprendizaje Activo**.
3. Exporta el paquete de datos desde **Dataset y Auditoría → Exportar paquete piloto (ZIP)** (`GET /api/ml/dataset/export`).
4. Importa ese ZIP en la estación de entrenamiento (`POST /api/ml/dataset/import`), crea una nueva versión de dataset, entrena, evalúa e importa el nuevo modelo validado al negocio.

## 6. Cumplimiento y licencias

- **Ultralytics YOLO11**: AGPL-3.0 / Licencia Enterprise requerida para despliegue comercial cerrado.
- **MediaPipe + Hand Landmarker**: Apache-2.0.
- **Tesseract / tessdata_fast**: Apache-2.0; **tesserocr**: MIT.
- **OpenCV / FastAPI / Angular**: Apache-2.0 / MIT.
- **Privacidad**: no almacena biometría ni reconocimiento facial; evita guardar rostros/imágenes innecesarias de clientes y aplica `RCM_RETENTION_DAYS`.
