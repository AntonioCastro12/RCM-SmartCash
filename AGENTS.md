# RCM SmartCash

## Alcance

Mantén el frontend en Angular 22 con Angular Material, componentes standalone y TypeScript estricto. Conserva las implementaciones funcionales de Python. La captura admite una cámara activa, ByteTrack sigue personas por sesión y MediaPipe detecta manos. La fase de efectivo permite administrar datos autorizados y presentar hipótesis experimentales. El conteo financiero, la biometría y el seguimiento entre cámaras quedan fuera.

## Frontend

- Ubica cada función en `frontend/src/app/features/`. Usa rutas con carga diferida, Signals para estado de interfaz, RxJS para operaciones asíncronas y servicios tipados con HttpClient para la API.
- Usa el tema oscuro de Angular Material. Verifica navegación con teclado y uso en pantallas estrechas.
- Las solicitudes usan rutas relativas `/api/`. Mantén el proxy de desarrollo de HTTP y WebSocket.

## Backend

- La aplicación FastAPI vive en `backend/app/main.py`. Mantén esquemas, captura y HTTP en módulos separados.
- Mantén una sola instancia de captura OpenCV por proceso. Los clientes consumen el último JPEG compartido y los cambios de fuente invalidan la transmisión anterior.
- Mide la resolución a partir de los fotogramas reales y los FPS a partir del tiempo transcurrido. Devuelve `null` para lecturas no disponibles y usa el estado desconectado al inicio.
- Mantén YOLO fuera del hilo de captura. El trabajador de inferencia consume el último fotograma disponible y descarta resultados de fuentes o configuraciones anteriores.
- Conserva la instancia de YOLO al desactivar y volver a activar la detección. ByteTrack consume las detecciones de esa misma inferencia. Mantén los parámetros del tracker en `backend/config/bytetrack.yaml`.
- Reinicia la sesión al perder la fuente, al cambiarla, al desactivar la IA o el seguimiento y al solicitar un reinicio. Usa `TrackingReference` (cámara, sesión e ID) para cualquier asociación. La selección es manual y una trayectoria finalizada exige una nueva selección.
- Limita el historial de centros y eventos. Registra transiciones y limita las actualizaciones repetidas por trayectoria. Prioriza el fotograma más reciente.
- Mantén MediaPipe en su trabajador y consume un solo fotograma pendiente junto con el resultado ByteTrack del mismo `frame_id`. Reinicia las trayectorias de manos al cambiar de fuente o sesión.
- Exige evidencia espacial y temporal para asociar manos. Conserva la incertidumbre ante solapamientos o cambios incompatibles y usa los gestos e interacciones solo como estimaciones experimentales.
- Guarda imágenes únicamente desde el comando explícito de captura. Usa el fotograma sin anotaciones y metadatos del mismo `frame_id`. Mantén `datasets/hands/` fuera del control de versiones.
- Mantén la transmisión original separada de la anotada y toma todas las métricas de fotogramas reales. Mantén los pesos en `backend/models/` y ejecuta la inferencia local.
- Mantén las URL de cámara fuera de respuestas y eventos. Trata el panel y la API como herramientas locales durante esta fase.
- Conserva centavos enteros en el catálogo. Registra procedencia, licencia y permiso antes de incorporar imágenes monetarias. Aprueba muestras explícitamente, mantén la imagen original y separa particiones por origen, sesión y ejemplar.
- Ejecuta el reconocimiento de efectivo sobre fotogramas recientes. Usa anotaciones y resultados del mismo frame para asociar manos. Conserva las hipótesis como experimentales y las puntuaciones separadas de las probabilidades calibradas. Los entrenamientos se solicitan de forma explícita y los pesos se activan manualmente.
- Fase 6 (MLOps y Laboratorio IA): el entrenamiento vive en `backend/app/ml/` y corre en un proceso independiente (`python -m app.ml.worker`) sin bloquear FastAPI. Valida el dataset y el presupuesto de hardware antes de entrenar; impide entrenamientos simultáneos y bloquea entrenamientos en `PILOT_MODE`.
- Mantén el Model Registry en `models/cash/` (`registry.json`, `active/`, `candidates/`, `archived/`, `checkpoints/`, `reports/`, `audit.jsonl`). Nunca actives automáticamente un modelo recién entrenado ni uses predicciones del modelo como etiquetas aprobadas en Active Learning. Verifica hashes SHA-256, evita path traversal y restringe activación, rollback e importación a administradores.

## Verificación en Windows

Ejecuta `npm.cmd run build` y `npm.cmd test -- --watch=false` en `frontend`. Ejecuta `.\.venv\Scripts\python.exe -m pytest -q` en `backend`. Consulta `README.md`, `TRAINING.md` y `DEPLOYMENT.md` para configurar, entrenar y desplegar.
