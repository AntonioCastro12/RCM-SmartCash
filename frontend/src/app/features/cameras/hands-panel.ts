import { DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatSelectModule } from '@angular/material/select';
import { MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS, MatSlideToggleModule } from '@angular/material/slide-toggle';
import { Gesture, HandEventType, HandSettings, InteractionState } from './hands-api';
import { HandsMonitor } from './hands-monitor';

@Component({
  selector: 'app-hands-panel',
  imports: [DatePipe, DecimalPipe, PercentPipe, MatButtonModule, MatFormFieldModule, MatInputModule,
    MatSelectModule, MatSlideToggleModule],
  providers: [{ provide: MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS, useValue: { disableToggleValue: true } }],
  templateUrl: './hands-panel.html',
  styleUrl: './hands-panel.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class HandsPanel {
  protected readonly monitor = inject(HandsMonitor);
  protected readonly recent = computed(() => this.monitor.events().slice(-8).reverse());
  protected readonly gestures: Record<Gesture, string> = {
    OPEN_HAND: 'Mano abierta', CLOSED_HAND: 'Mano cerrada', PINCH: 'Pinza',
    GRASP_CANDIDATE: 'Posible agarre', RELEASE_CANDIDATE: 'Posible liberación', HAND_APPROACH: 'Acercamiento',
    HAND_SEPARATION: 'Separación', COUNTING_CANDIDATE: 'Posible gesto repetitivo', UNKNOWN: 'Sin clasificar',
  };
  protected readonly interactions: Record<InteractionState, string> = {
    IDLE: 'Sin interacción', APPROACHING: 'Acercamiento', PROXIMITY: 'Proximidad en imagen',
    SEPARATING: 'Separación', INTERACTION_COMPLETED: 'Candidata completada', UNCERTAIN: 'Incierta',
  };
  protected readonly eventLabels: Record<HandEventType, string> = {
    hand_detected: 'Mano detectada', hand_tracking_started: 'Seguimiento iniciado',
    hand_tracking_updated: 'Posición actualizada', hand_tracking_lost: 'Mano fuera de vista',
    hand_tracking_recovered: 'Mano recuperada', hand_tracking_ended: 'Trayectoria finalizada',
    hand_associated: 'Persona asociada', hand_association_uncertain: 'Asociación incierta',
    hand_gesture_changed: 'Gesto actualizado', hand_interaction_started: 'Interacción iniciada',
    hand_interaction_completed: 'Interacción candidata completada', hand_interaction_uncertain: 'Interacción incierta',
  };

  protected number(event: Event, previous: number, key: 'detection_threshold' | 'presence_threshold'
    | 'handedness_threshold' | 'target_fps'): void {
    const element = event.target as HTMLInputElement;
    const value = element.valueAsNumber;
    const valid = element.validity.valid && Number.isFinite(value);
    element.value = String(previous);
    if (valid) {
      this.monitor.update({ [key]: value } as Partial<HandSettings>);
    }
  }
}
