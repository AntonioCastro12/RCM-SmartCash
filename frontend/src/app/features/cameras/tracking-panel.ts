import { DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS, MatSlideToggleModule } from '@angular/material/slide-toggle';
import { DetectionMonitor } from './detection-monitor';
import { TrackingEventType } from './tracking-api';
import { TrackingMonitor } from './tracking-monitor';

@Component({
  selector: 'app-tracking-panel',
  imports: [DatePipe, DecimalPipe, PercentPipe, MatButtonModule, MatFormFieldModule, MatInputModule, MatSlideToggleModule],
  providers: [{ provide: MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS, useValue: { disableToggleValue: true } }],
  templateUrl: './tracking-panel.html',
  styleUrl: './tracking-panel.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TrackingPanel {
  protected readonly tracking = inject(TrackingMonitor);
  private readonly detection = inject(DetectionMonitor);
  protected readonly recent = computed(() => this.tracking.events().slice(-8).reverse());
  protected readonly labels: Record<TrackingEventType, string> = {
    person_detected: 'Persona detectada',
    person_tracking_started: 'Seguimiento iniciado',
    person_tracking_updated: 'Posición actualizada',
    person_tracking_lost: 'Trayectoria perdida',
    person_tracking_recovered: 'Trayectoria recuperada',
    person_tracking_ended: 'Trayectoria finalizada',
    employee_selected: 'Empleado seleccionado',
    employee_selection_lost: 'Empleado fuera de vista',
    employee_deselected: 'Selección cancelada',
  };

  protected toggle(enabled: boolean): void {
    this.tracking.update({ enabled });
    if (enabled) {
      this.detection.view.set('processed');
    }
  }

  protected changeRecovery(event: Event, previous: number): void {
    const control = event.target as HTMLInputElement;
    const seconds = control.valueAsNumber;
    control.value = String(previous);
    if (seconds >= 0.2 && seconds <= 10) {
      this.tracking.update({ recovery_seconds: seconds });
    }
  }
}
