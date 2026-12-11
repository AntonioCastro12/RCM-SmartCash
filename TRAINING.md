# Guía de Entrenamiento, Evaluación y Optimización — RCM SmartCash (Fase 6)

Este documento describe el flujo completo para auditar, versionar, entrenar, evaluar, exportar e instalar modelos personalizados de reconocimiento de billetes y monedas mexicanas.

## 1. Clases oficiales del catálogo monetario

Los identificadores se mantienen estables entre todas las versiones del modelo (`backend/app/cash/catalog.json`):

- **Billetes**: `banknote_20`, `banknote_50`, `banknote_100`, `banknote_200`, `banknote_500`, `banknote_1000`
- **Monedas**: `coin_005`, `coin_010`, `coin_020`, `coin_050`, `coin_1`, `coin_2`, `coin_5`, `coin_10`, `coin_20`

Nunca se entrenan clases sin muestras suficientes y representativas. El validador reporta explícitamente las denominaciones elegibles y las pendientes.

## 2. Auditoría y validación del dataset

Antes de cualquier entrenamiento, ejecuta la auditoría automática desde **Laboratorio de Inteligencia Artificial → Dataset y Auditoría → Validar dataset** o por CLI:

```powershell
Set-Location 'C:\Users\antonio.castro\Documents\Desarrollo\RCM-SmartCash\backend'
.\.venv\Scripts\python.exe -c "import json; from app.cash.store import DatasetStore; from app.ml.dataset_ops import audit_dataset; print(json.dumps(audit_dataset(DatasetStore()), indent=2, ensure_ascii=False))"
```

La auditoría verifica:
- Imágenes totales, objetos anotados, distribución por denominación y familia monetaria.
- Duplicados exactos (SHA-256) y duplicados perceptuales (dHash, distancia Hamming ≤ 6).
- Imágenes corruptas o faltantes y bounding boxes fuera de límites.
- Desenfoque (varianza Laplaciana < 45), objetos demasiado pequeños (< 24 px o < 0.2% del área), iluminación (oscura / normal / brillante).
- Billetes ocluidos, doblados, apilados y monedas ocluidas.
- Fugas de datos entre `train`, `val` y `test` (misma sesión, ejemplar, origen o duplicado perceptual en distintas particiones).
- Procedencia y licencia de cada muestra.

## 3. Preparación y versionado sin fugas (70% / 20% / 10%)

Crea una versión inmutable en `datasets/cash/versions/<version_id>/` desde la UI o mediante API (`POST /api/ml/dataset/versions`):

- Agrupa muestras por `specimen`, `session` y `source` para impedir que fotogramas consecutivos o derivados de una misma fotografía aparezcan en distintos conjuntos.
- Genera automáticamente `data.yaml`, `manifest.json` con trazabilidad de procedencia y pesos de balanceo por clase.
- Mantiene el conjunto `test` estrictamente independiente del ajuste del modelo.

## 4. Entrenamiento personalizado (UI y CLI)

### Desde Angular (recomendado)
1. Asegúrate de estar en `TRAINING_MODE`.
2. Abre **Laboratorio de Inteligencia Artificial → Entrenamiento y Métricas**.
3. Selecciona la versión del dataset, modelo base (`yolo11n.pt`, `yolo11s.pt` u otro compatible en `backend/models/`), dispositivo (`auto`, `cpu`, `cuda:0`), `epochs` (valor inicial sugerido: `100`), `batch_size` (auto según RAM/VRAM), `imgsz` (`640` inicial; `960` o `1280` para monedas pequeñas cuando el hardware lo permita) y `patience` (`20`).
4. Activa **Aumento de datos realista** solo si confirmaste permiso de transformación (`permit_transform`). Los aumentos (rotación, perspectiva, escala, desenfoque por movimiento, sombras, reflejos, ruido, compresión JPEG, oclusión parcial) se aplican **únicamente al conjunto `train`**.
5. Pulsa **Iniciar entrenamiento**. El proceso se ejecuta de forma independiente (`python -m app.ml.worker`) sin bloquear FastAPI y reporta progreso, curvas y logs por WebSocket (`/api/ml/ws`).
6. Puedes cancelar en cualquier momento conservando `last.pt` y reanudar posteriormente con **Reanudar desde checkpoint**.

### Desde CLI (validación y entrenamiento directo)
```powershell
Set-Location 'C:\Users\antonio.castro\Documents\Desarrollo\RCM-SmartCash\backend'
# 1) Validar cobertura sin entrenar
.\.venv\Scripts\python.exe scripts/train_cash_model.py

# 2) Entrenar explícitamente cuando existan particiones aprobadas suficientes
.\.venv\Scripts\python.exe scripts/train_cash_model.py --train --epochs 100 --batch 8 --imgsz 640 --patience 20 --base models/yolo11n.pt
```

> **Nota sobre modelos separados vs. unificado**: El pipeline admite `architecture_mode`: `unified`, `banknotes_only` y `coins_only` para comparar objetivamente métricas reales en el conjunto de prueba cuando existan suficientes muestras de ambos tipos.

## 5. Evaluación del modelo

Al finalizar el entrenamiento, el trabajador evalúa automáticamente `best.pt` sobre `test` y genera `models/cash/reports/<job_id>/evaluation_report.json` con:
- Precision, Recall, F1, mAP50, mAP50-95 globales y por denominación.
- Matriz de confusión y conteo específico de pares críticos (`banknote_20` vs `banknote_50`, `coin_1`/`coin_2`/`coin_5`, `coin_10` vs `coin_20`).
- Tasa de falsos positivos sobre imágenes negativas sin efectivo.
- Latencia media de inferencia (ms), FPS, consumo de RAM y VRAM.

## 6. Exportación y optimización para producción (CPU-first)

Para optimizar en equipos piloto sin GPU dedicada:

```powershell
# Instalar dependencias opcionales de exportación en la estación de entrenamiento
.\.venv\Scripts\python.exe -m pip install onnx onnxruntime openvino
```

Luego exporta desde **Registro de Modelos** o `POST /api/ml/models/{model_id}/export` (`onnx`, `openvino`, o `tensorrt` en GPU CUDA). Compara latencia y mAP50 por denominación antes de aprobar y activar.

## 7. Cómo mejorar el modelo con datos reales del negocio piloto

1. Recopila sesiones variadas en el establecimiento (distintas distancias, iluminación real, billetes doblados/parcialmente ocluidos, manos en movimiento y negativos sin efectivo como recibos, teléfonos y manos vacías).
2. Asigna identificadores distintos de `session` y `specimen` por jornada y ejemplar físico para garantizar particiones independientes.
3. Usa **Aprendizaje Activo** para capturar automáticamente casos difíciles (baja confianza, discrepancias modelo/OCR, objetos desconocidos), corrige manualmente sus etiquetas y apruébalos.
4. Versiona el dataset, entrena una nueva versión `CANDIDATE`, compárala contra el modelo `ACTIVE` en **Registro de Modelos** y activa solo si demuestra mejora real en el conjunto de prueba.
