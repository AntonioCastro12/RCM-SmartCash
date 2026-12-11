import { DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatSelectModule } from '@angular/material/select';
import { MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS, MatSlideToggleModule } from '@angular/material/slide-toggle';
import { DetectionStatus, imageSizes } from './detection-api';
import { DetectionMonitor } from './detection-monitor';

const labels: Record<DetectionStatus['state'], string> = {
  disabled: 'Desactivada',
  waiting_camera: 'Esperando video',
  loading: 'Preparando YOLO11n',
  running: 'En ejecución',
  error: 'Error de procesamiento',
};

@Component({
  selector: 'app-detection-panel',
  imports: [
    DatePipe, DecimalPipe, PercentPipe, MatButtonModule, MatFormFieldModule, MatInputModule,
    MatSelectModule, MatSlideToggleModule,
  ],
  providers: [{ provide: MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS, useValue: { disableToggleValue: true } }],
  templateUrl: './detection-panel.html',
  styleUrl: './detection-panel.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class DetectionPanel {
  protected readonly monitor = inject(DetectionMonitor);
  readonly cameraConnected = input.required<boolean>();
  protected readonly imageSizes = imageSizes;
  protected readonly readings = computed(() => this.cameraConnected() ? this.monitor.status() : null);
  protected readonly label = computed(() => {
    const status = this.monitor.status();
    if (!status) {
      return this.monitor.unavailable() ? 'Sin conexión con la detección' : 'Consultando detección';
    }
    if (!this.cameraConnected() && (status.state === 'running' || status.state === 'loading')) {
      return 'Esperando video';
    }
    return labels[status.state];
  });
  protected readonly maxConfidence = computed(() => {
    const people = this.readings()?.people;
    return people?.length ? Math.max(...people.map((person) => person.confidence)) : null;
  });

  protected saveConfidence(event: Event, previous: number): void {
    const input = event.target as HTMLInputElement;
    const confidence = input.valueAsNumber;
    input.value = String(Math.round(previous * 100));
    if (Number.isInteger(confidence) && confidence >= 5 && confidence <= 95) {
      this.monitor.update({ confidence: confidence / 100 });
    }
  }
}
