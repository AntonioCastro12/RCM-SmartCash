import { HttpClient, HttpErrorResponse, HttpHeaders } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { concatWith, defer, Observable, throwError } from 'rxjs';
import { webSocket } from 'rxjs/webSocket';
import { Acquisition, Annotation } from '../cash/cash-api';

export type OperationMode = 'PILOT_MODE' | 'TRAINING_MODE';
export type ModelState =
  | 'TRAINING'
  | 'TRAINING_FAILED'
  | 'CANDIDATE'
  | 'VALIDATED'
  | 'APPROVED'
  | 'ACTIVE'
  | 'ARCHIVED'
  | 'REJECTED';

export interface HardwareInfo {
  cpu_model: string;
  cpu_cores_logical: number;
  cpu_cores_physical: number;
  ram_total_gb: number;
  ram_available_gb: number;
  disk_free_gb: number;
  cuda_available: boolean;
  gpu_count: number;
  gpu_name: string | null;
  vram_total_gb: number | null;
  vram_free_gb: number | null;
  pytorch_version: string | null;
  ultralytics_version: string | null;
  onnx_available: boolean;
  openvino_available: boolean;
  recommended_device: string;
  recommended_batch_size: number;
  recommended_imgsz: number;
  base_models: { name: string; path: string; size_mb: number }[];
}

export interface ModeConfig {
  operation_mode: OperationMode;
  retention_days: number;
  store_customer_frames: boolean;
}

export interface DatasetAuditReport {
  generated_at: string;
  total_images: number;
  rejected_images: number;
  by_status: Record<string, number>;
  by_split: Record<string, number>;
  total_annotated_objects: number;
  negative_images: number;
  distribution_by_denomination_images: Record<string, number>;
  distribution_by_denomination_objects: Record<string, number>;
  approved_by_split_and_class: Record<string, Record<string, number>>;
  distribution_by_family: Record<string, number>;
  eligible_classes: string[];
  unsupported_classes: string[];
  insufficient_classes: Record<string, Record<string, number>>;
  exact_duplicates: unknown[];
  perceptual_duplicates: unknown[];
  corrupt_images: unknown[];
  missing_images: unknown[];
  invalid_annotations: unknown[];
  blurry_images: unknown[];
  small_objects: unknown[];
  occluded_banknotes: number;
  occluded_coins: number;
  folded_banknotes: number;
  stacked_banknotes: number;
  lighting_distribution: Record<string, number>;
  split_leakage: unknown[];
  provenance: { source: string; license: string; sample_count: number }[];
  ready_for_training: boolean;
  blocking_issues: string[];
}

export interface DatasetVersion {
  version_id: string;
  created_at: string;
  notes: string;
  ratios: { train: number; val: number; test: number };
  split_counts: Record<string, number>;
  eligible_classes: string[];
  unsupported_classes: string[];
  total_samples: number;
}

export interface EpochRecord {
  epoch: number;
  total_epochs: number;
  elapsed_seconds: number;
  eta_seconds: number;
  train_loss: number | null;
  val_box_loss: number | null;
  val_cls_loss: number | null;
  precision: number | null;
  recall: number | null;
  map50: number | null;
  map50_95: number | null;
}

export interface TrainingJob {
  job_id: string;
  status: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'CANCELLED' | 'FAILED';
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  current_epoch: number;
  total_epochs: number;
  progress_pct: number;
  elapsed_seconds: number;
  eta_seconds: number | null;
  epoch_history: EpochRecord[];
  last_checkpoint: string | null;
  model_id: string | null;
  metrics: ModelMetrics | null;
  error: string | null;
  warnings: string[];
  config: Record<string, unknown>;
}

export interface ModelMetrics {
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  map50?: number | null;
  map50_95?: number | null;
  inference_ms?: number | null;
  fps?: number | null;
  ram_mb?: number | null;
  vram_mb?: number | null;
  negative_fp_rate?: number | null;
  per_class?: Record<string, { precision: number; recall: number; f1: number; map50: number; map50_95: number }>;
  confusion_matrix?: { labels: string[]; matrix: number[][] };
  critical_confusions?: Record<string, number>;
}

export interface ModelRecord {
  model_id: string;
  version: string;
  trained_at: string;
  base_model: string;
  architecture: string;
  dataset_version: string;
  supported_classes: string[];
  pending_classes: string[];
  metrics: ModelMetrics;
  sha256: string;
  license: string;
  source: string;
  status: ModelState;
  weights_path: string;
  exports: Record<string, { path: string; exported_at: string }>;
  cpu_compatible: boolean;
  gpu_compatible: boolean;
  per_class_thresholds: Record<string, number>;
  is_technical_smoke_test: boolean;
}

export interface ActiveLearningItem {
  id: string;
  created_at: string;
  status: 'pending_review' | 'approved' | 'rejected';
  reasons: string[];
  frame_id: number | null;
  model_version: string | null;
  width: number;
  height: number;
  proposed_annotations: (Annotation & { predicted_score?: number | null })[];
}

export interface MlWsMessage {
  mode: OperationMode;
  active_job: TrainingJob | null;
  events: { event_id: string; event_type: string; timestamp: string; [key: string]: unknown }[];
}

export interface StartTrainingPayload {
  dataset_version: string;
  base_model: string;
  epochs: number;
  batch_size: number | null;
  imgsz: 320 | 416 | 512 | 640 | 960 | 1280;
  lr0: number;
  optimizer: 'auto' | 'SGD' | 'Adam' | 'AdamW' | 'RMSProp';
  weight_decay: number;
  patience: number;
  workers: number;
  device: string;
  seed: number;
  amp: boolean;
  enable_augmentation: boolean;
  permit_transform: boolean;
  architecture_mode: 'unified' | 'banknotes_only' | 'coins_only';
  authorized_start: true;
}

export function mlError(error: unknown): string {
  const detail: unknown = error instanceof HttpErrorResponse ? error.error?.detail : null;
  return typeof detail === 'string' ? detail : 'No se pudo completar la operación del Laboratorio de IA.';
}

@Injectable({ providedIn: 'root' })
export class MlApi {
  private readonly http = inject(HttpClient);
  readonly base = '/api/ml';

  mode() { return this.http.get<ModeConfig>(`${this.base}/mode`); }
  setMode(operation_mode: OperationMode, retention_days?: number) {
    return this.http.put<ModeConfig>(`${this.base}/mode`, { operation_mode, retention_days });
  }
  hardware() { return this.http.get<HardwareInfo>(`${this.base}/hardware`); }

  datasetAudit() { return this.http.get<DatasetAuditReport>(`${this.base}/dataset/audit`); }
  validateDataset(min_train_per_class = 5, min_val_per_class = 1, min_test_per_class = 1) {
    return this.http.post<DatasetAuditReport>(`${this.base}/dataset/validate`, {
      min_train_per_class,
      min_val_per_class,
      min_test_per_class,
    });
  }
  datasetVersions() { return this.http.get<{ versions: DatasetVersion[] }>(`${this.base}/dataset/versions`); }
  createDatasetVersion(payload: {
    train_ratio: number;
    val_ratio: number;
    test_ratio: number;
    seed: number;
    respect_existing_splits: boolean;
    notes: string;
  }) {
    return this.http.post<DatasetVersion>(`${this.base}/dataset/versions`, payload);
  }
  importDatasetBundle(file: File) {
    return this.http.post<{ added: number; duplicates: number; errors: string[] }>(
      `${this.base}/dataset/import`,
      file,
      { headers: new HttpHeaders({ 'Content-Type': 'application/octet-stream' }) },
    );
  }

  jobs() { return this.http.get<{ jobs: TrainingJob[] }>(`${this.base}/training/jobs`); }
  jobLogs(jobId: string) { return this.http.get<{ job_id: string; lines: string[] }>(`${this.base}/training/jobs/${jobId}/logs`); }
  startTraining(payload: StartTrainingPayload) { return this.http.post<TrainingJob>(`${this.base}/training/start`, payload); }
  cancelTraining(jobId: string) { return this.http.post<TrainingJob>(`${this.base}/training/jobs/${jobId}/cancel`, {}); }
  resumeTraining(jobId: string) { return this.http.post<TrainingJob>(`${this.base}/training/jobs/${jobId}/resume`, {}); }

  models() { return this.http.get<{ active_model_id: string | null; models: ModelRecord[] }>(`${this.base}/models`); }
  compareModels(ids: string[]) {
    return this.http.get<{ compared: Record<string, unknown>[] }>(`${this.base}/models/compare`, {
      params: { ids: ids.join(',') },
    });
  }
  approveModel(modelId: string) { return this.http.post<ModelRecord>(`${this.base}/models/${modelId}/approve`, {}); }
  rejectModel(modelId: string, reason: string) { return this.http.post<ModelRecord>(`${this.base}/models/${modelId}/reject`, { reason }); }
  activateModel(modelId: string) { return this.http.post<ModelRecord>(`${this.base}/models/${modelId}/activate`, {}); }
  rollbackModel(target_model_id?: string) {
    return this.http.post<ModelRecord>(`${this.base}/models/rollback`, { target_model_id: target_model_id ?? null });
  }
  exportModel(modelId: string, format: 'onnx' | 'openvino' | 'tensorrt', imgsz: 320 | 416 | 512 | 640 | 960 | 1280) {
    return this.http.post<ModelRecord>(`${this.base}/models/${modelId}/export`, { format, imgsz, half: false, int8: false });
  }
  importModelBundle(file: File) {
    return this.http.post<ModelRecord>(`${this.base}/models/import`, file, {
      headers: new HttpHeaders({ 'Content-Type': 'application/octet-stream' }),
    });
  }

  activeLearning(status = 'pending_review') {
    return this.http.get<{ items: ActiveLearningItem[] }>(`${this.base}/active-learning`, { params: { status } });
  }
  activeLearningImage(id: string) { return `${this.base}/active-learning/${id}/image`; }
  approveActiveItem(id: string, annotations: Annotation[], acquisition: Acquisition) {
    return this.http.post(`${this.base}/active-learning/${id}/approve`, {
      annotations,
      acquisition,
      approve_for_training: true,
    });
  }
  rejectActiveItem(id: string, reason: string) {
    return this.http.post(`${this.base}/active-learning/${id}/reject`, { reason });
  }

  messages(): Observable<MlWsMessage> {
    return defer(() => {
      const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
      return webSocket<MlWsMessage>(`${scheme}//${location.host}${this.base}/ws`).pipe(
        concatWith(throwError(() => new Error('WebSocket ML cerrado'))),
      );
    });
  }
}
