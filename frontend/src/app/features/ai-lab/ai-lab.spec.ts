import { TestBed } from '@angular/core/testing';
import { NEVER, of } from 'rxjs';
import { AiLab } from './ai-lab';
import { MlApi } from './ml-api';

describe('Laboratorio de Inteligencia Artificial', () => {
  const mockApi = {
    base: '/api/ml',
    mode: () => of({ operation_mode: 'TRAINING_MODE', retention_days: 30, store_customer_frames: false }),
    hardware: () =>
      of({
        cpu_model: 'TestCPU',
        cpu_cores_logical: 8,
        cpu_cores_physical: 4,
        ram_total_gb: 16,
        ram_available_gb: 10,
        disk_free_gb: 120,
        cuda_available: false,
        gpu_count: 0,
        gpu_name: null,
        vram_total_gb: null,
        vram_free_gb: null,
        pytorch_version: '2.15.0+cpu',
        ultralytics_version: '8.4.234',
        onnx_available: false,
        openvino_available: false,
        recommended_device: 'cpu',
        recommended_batch_size: 4,
        recommended_imgsz: 640,
        base_models: [{ name: 'yolo11n.pt', path: 'models/yolo11n.pt', size_mb: 5.4 }],
      }),
    datasetAudit: () =>
      of({
        generated_at: '2026-12-11T00:00:00Z',
        total_images: 14,
        rejected_images: 0,
        by_status: { pending: 14 },
        by_split: { train: 14 },
        total_annotated_objects: 20,
        negative_images: 0,
        distribution_by_denomination_images: { banknote_20: 1 },
        distribution_by_denomination_objects: { banknote_20: 1 },
        approved_by_split_and_class: { train: {}, val: {}, test: {} },
        distribution_by_family: { banknote_G: 6 },
        eligible_classes: [],
        unsupported_classes: ['banknote_20'],
        insufficient_classes: { banknote_20: { train: 0, val: 0, test: 0 } },
        exact_duplicates: [],
        perceptual_duplicates: [],
        corrupt_images: [],
        missing_images: [],
        invalid_annotations: [],
        blurry_images: [],
        small_objects: [],
        occluded_banknotes: 0,
        occluded_coins: 0,
        folded_banknotes: 0,
        stacked_banknotes: 0,
        lighting_distribution: { dark: 0, normal: 14, bright: 0 },
        split_leakage: [],
        provenance: [],
        ready_for_training: false,
        blocking_issues: ['Ninguna denominación cumple el mínimo aprobado.'],
      }),
    datasetVersions: () => of({ versions: [] }),
    jobs: () => of({ jobs: [] }),
    models: () => of({ active_model_id: null, models: [] }),
    activeLearning: () => of({ items: [] }),
    messages: () => NEVER,
  };

  beforeEach(() =>
    TestBed.configureTestingModule({
      imports: [AiLab],
      providers: [{ provide: MlApi, useValue: mockApi }],
    }),
  );

  it('muestra el encabezado, hardware real y estado del dataset sin inventar métricas', () => {
    const fixture = TestBed.createComponent(AiLab);
    fixture.detectChanges();
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('Laboratorio de Inteligencia Artificial');
    expect(text).toContain('TRAINING_MODE');
    expect(text).toContain('Sin GPU NVIDIA CUDA');
    expect(text).toContain('14');
    expect(text).toContain('Ninguna denominación cumple el mínimo aprobado.');
  });
});
