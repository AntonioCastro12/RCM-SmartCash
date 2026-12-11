import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormsModule } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatCheckboxModule } from '@angular/material/checkbox';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatProgressBarModule } from '@angular/material/progress-bar';
import { MatSelectModule } from '@angular/material/select';
import { MatTabsModule } from '@angular/material/tabs';
import { finalize, retry, timer } from 'rxjs';
import { Acquisition, Annotation } from '../cash/cash-api';
import {
  ActiveLearningItem,
  DatasetAuditReport,
  DatasetVersion,
  EpochRecord,
  HardwareInfo,
  MlApi,
  ModeConfig,
  ModelRecord,
  OperationMode,
  StartTrainingPayload,
  TrainingJob,
  mlError,
} from './ml-api';

const DENOMINATION_LABELS: Record<string, string> = {
  banknote_20: 'Billete $20',
  banknote_50: 'Billete $50',
  banknote_100: 'Billete $100',
  banknote_200: 'Billete $200',
  banknote_500: 'Billete $500',
  banknote_1000: 'Billete $1000',
  coin_005: 'Moneda 5¢',
  coin_010: 'Moneda 10¢',
  coin_020: 'Moneda 20¢',
  coin_050: 'Moneda 50¢',
  coin_1: 'Moneda $1',
  coin_2: 'Moneda $2',
  coin_5: 'Moneda $5',
  coin_10: 'Moneda $10',
  coin_20: 'Moneda $20',
};

@Component({
  selector: 'app-ai-lab',
  imports: [
    DecimalPipe,
    FormsModule,
    MatButtonModule,
    MatCheckboxModule,
    MatFormFieldModule,
    MatInputModule,
    MatProgressBarModule,
    MatSelectModule,
    MatTabsModule,
  ],
  templateUrl: './ai-lab.html',
  styleUrl: './ai-lab.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AiLab {
  protected readonly api = inject(MlApi);
  private readonly destroy = inject(DestroyRef);

  protected readonly classIds = Object.keys(DENOMINATION_LABELS);
  protected readonly modeConfig = signal<ModeConfig | null>(null);
  protected readonly hardware = signal<HardwareInfo | null>(null);
  protected readonly audit = signal<DatasetAuditReport | null>(null);
  protected readonly versions = signal<DatasetVersion[]>([]);
  protected readonly jobs = signal<TrainingJob[]>([]);
  protected readonly selectedJobId = signal<string | null>(null);
  protected readonly jobLogs = signal<string[]>([]);
  protected readonly models = signal<ModelRecord[]>([]);
  protected readonly activeModelId = signal<string | null>(null);
  protected readonly compareSelection = signal<string[]>([]);
  protected readonly comparisonResult = signal<Record<string, unknown>[] | null>(null);
  protected readonly activeQueue = signal<ActiveLearningItem[]>([]);
  protected readonly wsEvents = signal<{ event_type: string; timestamp: string }[]>([]);

  protected readonly busy = signal(false);
  protected readonly notice = signal('');
  protected readonly error = signal('');

  // Version creation form
  protected versionForm = {
    train_ratio: 0.7,
    val_ratio: 0.2,
    test_ratio: 0.1,
    seed: 42,
    respect_existing_splits: true,
    notes: '',
  };

  // Training form (defaults as initial suggestions, not optimized values)
  protected trainForm: StartTrainingPayload = {
    dataset_version: '',
    base_model: 'yolo11n.pt',
    epochs: 100,
    batch_size: null,
    imgsz: 640,
    lr0: 0.01,
    optimizer: 'auto',
    weight_decay: 0.0005,
    patience: 20,
    workers: 0,
    device: 'auto',
    seed: 42,
    amp: true,
    enable_augmentation: false,
    permit_transform: false,
    architecture_mode: 'unified',
    authorized_start: true,
  };

  protected reviewMeta: Acquisition = {
    authorized: false,
    source: 'Revisión piloto',
    license: 'Uso interno autorizado',
    split: 'train',
  };

  protected readonly selectedJob = computed(() => {
    const id = this.selectedJobId();
    const list = this.jobs();
    return list.find((j) => j.job_id === id) ?? list[0] ?? null;
  });

  protected readonly runningJob = computed(
    () => this.jobs().find((j) => j.status === 'RUNNING' || j.status === 'QUEUED') ?? null,
  );

  protected readonly denominationRows = computed(() => {
    const report = this.audit();
    if (!report) return [];
    const maxVal = Math.max(1, ...Object.values(report.distribution_by_denomination_images));
    return this.classIds.map((id) => {
      const images = report.distribution_by_denomination_images[id] ?? 0;
      const objects = report.distribution_by_denomination_objects[id] ?? 0;
      const eligible = report.eligible_classes.includes(id);
      return {
        id,
        label: DENOMINATION_LABELS[id] ?? id,
        images,
        objects,
        eligible,
        pct: Math.round((images / maxVal) * 100),
      };
    });
  });

  protected readonly lossPoints = computed(() => this.buildSeries(this.selectedJob()?.epoch_history ?? [], 'train_loss'));
  protected readonly precisionPoints = computed(() => this.buildSeries(this.selectedJob()?.epoch_history ?? [], 'precision'));
  protected readonly recallPoints = computed(() => this.buildSeries(this.selectedJob()?.epoch_history ?? [], 'recall'));
  protected readonly map50Points = computed(() => this.buildSeries(this.selectedJob()?.epoch_history ?? [], 'map50'));
  protected readonly map5095Points = computed(() => this.buildSeries(this.selectedJob()?.epoch_history ?? [], 'map50_95'));

  constructor() {
    this.refreshAll();
    this.api
      .messages()
      .pipe(
        retry({ delay: () => timer(2500) }),
        takeUntilDestroyed(this.destroy),
      )
      .subscribe((msg) => {
        if (msg.active_job) {
          this.jobs.update((list) => {
            const others = list.filter((j) => j.job_id !== msg.active_job!.job_id);
            return [msg.active_job!, ...others];
          });
          if (!this.selectedJobId()) {
            this.selectedJobId.set(msg.active_job.job_id);
          }
          if (msg.active_job.status === 'RUNNING' || msg.active_job.status === 'COMPLETED') {
            this.loadLogs(msg.active_job.job_id);
          }
        }
        if (msg.events?.length) {
          this.wsEvents.update((prev) => [...msg.events, ...prev].slice(0, 40));
          const refreshNeeded = msg.events.some((e) =>
            ['training_completed', 'model_approved', 'model_activated', 'model_rollback_completed'].includes(e.event_type),
          );
          if (refreshNeeded) {
            this.loadModels();
            this.loadJobs();
          }
        }
      });
  }

  protected labelFor(classId: string): string {
    return DENOMINATION_LABELS[classId] ?? classId;
  }

  protected formatDuration(seconds: number | null | undefined): string {
    if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return '—';
    const s = Math.max(0, Math.round(seconds));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return m > 0 ? `${m}m ${rem}s` : `${rem}s`;
  }

  protected refreshAll(): void {
    this.api.mode().pipe(takeUntilDestroyed(this.destroy)).subscribe({ next: (m) => this.modeConfig.set(m) });
    this.api.hardware().pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: (hw) => {
        this.hardware.set(hw);
        if (hw?.base_models?.length && !hw.base_models.some((b) => b.name === this.trainForm.base_model)) {
          this.trainForm.base_model = hw.base_models[0].name;
        }
      },
    });
    this.loadAudit();
    this.loadVersions();
    this.loadJobs();
    this.loadModels();
    this.loadActiveLearning();
  }

  protected switchMode(mode: OperationMode): void {
    this.runOp(this.api.setMode(mode), (cfg) => {
      this.modeConfig.set(cfg);
      this.notice.set(`Modo de operación actualizado a ${cfg.operation_mode}.`);
    });
  }

  protected loadAudit(): void {
    this.api.datasetAudit().pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: (r) => this.audit.set(r),
      error: (err) => this.error.set(mlError(err)),
    });
  }

  protected validateDataset(): void {
    this.runOp(this.api.validateDataset(), (report) => {
      this.audit.set(report);
      this.notice.set(
        report.ready_for_training
          ? 'Validación completada: el dataset cumple requisitos mínimos para entrenar.'
          : 'Validación completada con observaciones pendientes antes de entrenar.',
      );
    });
  }

  protected loadVersions(): void {
    this.api.datasetVersions().pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: (res) => {
        this.versions.set(res.versions);
        if (!this.trainForm.dataset_version && res.versions.length) {
          this.trainForm.dataset_version = res.versions[0].version_id;
        }
      },
    });
  }

  protected createVersion(): void {
    this.runOp(this.api.createDatasetVersion(this.versionForm), (ver) => {
      this.loadVersions();
      this.trainForm.dataset_version = ver.version_id;
      this.notice.set(`Versión de dataset creada: ${ver.version_id}.`);
    });
  }

  protected importDatasetBundle(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    this.runOp(this.api.importDatasetBundle(file), (res) => {
      this.loadAudit();
      this.notice.set(`Paquete importado: ${res.added} agregadas, ${res.duplicates} duplicadas.`);
      input.value = '';
    });
  }

  protected loadJobs(): void {
    this.api.jobs().pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: (res) => {
        this.jobs.set(res.jobs);
        if (!this.selectedJobId() && res.jobs.length) {
          this.selectedJobId.set(res.jobs[0].job_id);
          this.loadLogs(res.jobs[0].job_id);
        }
      },
    });
  }

  protected selectJob(jobId: string): void {
    this.selectedJobId.set(jobId);
    this.loadLogs(jobId);
  }

  protected loadLogs(jobId: string): void {
    this.api.jobLogs(jobId).pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: (res) => this.jobLogs.set(res.lines),
    });
  }

  protected startTraining(): void {
    if (!this.trainForm.dataset_version) {
      this.error.set('Crea o selecciona una versión del dataset antes de iniciar un entrenamiento.');
      return;
    }
    this.runOp(this.api.startTraining(this.trainForm), (job) => {
      this.selectedJobId.set(job.job_id);
      this.loadJobs();
      this.notice.set(`Entrenamiento en cola: ${job.job_id}.`);
    });
  }

  protected cancelJob(jobId: string): void {
    this.runOp(this.api.cancelTraining(jobId), () => {
      this.loadJobs();
      this.notice.set(`Cancelación solicitada para ${jobId}.`);
    });
  }

  protected resumeJob(jobId: string): void {
    this.runOp(this.api.resumeTraining(jobId), (job) => {
      this.selectedJobId.set(job.job_id);
      this.loadJobs();
      this.notice.set(`Entrenamiento reanudado desde checkpoint: ${job.job_id}.`);
    });
  }

  protected loadModels(): void {
    this.api.models().pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: (res) => {
        this.models.set(res.models);
        this.activeModelId.set(res.active_model_id);
      },
    });
  }

  protected approveModel(modelId: string): void {
    this.runOp(this.api.approveModel(modelId), () => {
      this.loadModels();
      this.notice.set(`Modelo ${modelId} aprobado (aún no activo).`);
    });
  }

  protected activateModel(modelId: string): void {
    this.runOp(this.api.activateModel(modelId), () => {
      this.loadModels();
      this.notice.set(`Modelo ${modelId} activado para inferencia en cámara.`);
    });
  }

  protected rejectModel(modelId: string): void {
    this.runOp(this.api.rejectModel(modelId, 'Rechazado desde Laboratorio IA'), () => {
      this.loadModels();
      this.notice.set(`Modelo ${modelId} rechazado.`);
    });
  }

  protected rollback(targetId?: string): void {
    this.runOp(this.api.rollbackModel(targetId), (restored) => {
      this.loadModels();
      this.notice.set(`Rollback completado. Modelo activo restaurado: ${restored.version}.`);
    });
  }

  protected exportModel(modelId: string, format: 'onnx' | 'openvino'): void {
    this.runOp(this.api.exportModel(modelId, format, 640), () => {
      this.loadModels();
      this.notice.set(`Modelo ${modelId} exportado a ${format.toUpperCase()}.`);
    });
  }

  protected importModelBundle(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    this.runOp(this.api.importModelBundle(file), (rec) => {
      this.loadModels();
      this.notice.set(`Modelo externo importado como CANDIDATE: ${rec.version}.`);
      input.value = '';
    });
  }

  protected toggleCompare(modelId: string): void {
    this.compareSelection.update((sel) =>
      sel.includes(modelId) ? sel.filter((id) => id !== modelId) : [...sel, modelId].slice(-4),
    );
  }

  protected runCompare(): void {
    const ids = this.compareSelection();
    if (ids.length < 2) {
      this.error.set('Selecciona al menos dos versiones para comparar.');
      return;
    }
    this.runOp(this.api.compareModels(ids), (res) => {
      this.comparisonResult.set(res.compared);
    });
  }

  protected loadActiveLearning(): void {
    this.api.activeLearning('pending_review').pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: (res) => this.activeQueue.set(res.items),
    });
  }

  protected approveActiveItem(item: ActiveLearningItem): void {
    if (!this.reviewMeta.authorized || !this.reviewMeta.source.trim() || !this.reviewMeta.license.trim()) {
      this.error.set('Confirma autorización, origen y licencia antes de aprobar muestras de aprendizaje activo.');
      return;
    }
    const cleanAnnotations: Annotation[] = item.proposed_annotations.map((a) => ({
      class_id: a.class_id,
      box: a.box,
      side: a.side,
      folded: a.folded,
      occluded: a.occluded,
      overlapping: a.overlapping,
    }));
    this.runOp(this.api.approveActiveItem(item.id, cleanAnnotations, this.reviewMeta), () => {
      this.loadActiveLearning();
      this.loadAudit();
      this.notice.set('Muestra revisada y aprobada para el dataset.');
    });
  }

  protected rejectActiveItem(itemId: string): void {
    this.runOp(this.api.rejectActiveItem(itemId, 'Descartada en revisión manual'), () => {
      this.loadActiveLearning();
      this.notice.set('Muestra descartada de la cola de aprendizaje activo.');
    });
  }

  private runOp<T>(obs: import('rxjs').Observable<T>, onSuccess: (val: T) => void): void {
    this.busy.set(true);
    this.error.set('');
    this.notice.set('');
    obs
      .pipe(
        takeUntilDestroyed(this.destroy),
        finalize(() => this.busy.set(false)),
      )
      .subscribe({
        next: onSuccess,
        error: (err) => this.error.set(mlError(err)),
      });
  }

  private buildSeries(history: EpochRecord[], key: keyof EpochRecord): string {
    const valid = history
      .map((row, idx) => ({ idx, val: row[key] }))
      .filter((p): p is { idx: number; val: number } => typeof p.val === 'number' && Number.isFinite(p.val));
    if (valid.length < 2) return '';
    const maxIdx = Math.max(1, history.length - 1);
    const maxVal = Math.max(0.001, ...valid.map((p) => p.val));
    return valid
      .map((p) => {
        const x = Math.round((p.idx / maxIdx) * 280 + 10);
        const y = Math.round(90 - (p.val / maxVal) * 78);
        return `${x},${y}`;
      })
      .join(' ');
  }
}
