import { HttpErrorResponse } from '@angular/common/http';
import { computed, DestroyRef, inject, Injectable, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { finalize, retry, timeout, timer } from 'rxjs';
import { DetectionApi, DetectionSettings, DetectionStatus } from './detection-api';

export type VideoView = 'original' | 'processed';

@Injectable()
export class DetectionMonitor {
  private readonly api = inject(DetectionApi);
  private readonly destroyRef = inject(DestroyRef);
  readonly status = signal<DetectionStatus | null>(null);
  readonly settings = computed(() => this.status()?.settings);
  readonly unavailable = signal(false);
  readonly pending = signal(false);
  readonly error = signal('');
  readonly view = signal<VideoView>('original');
  readonly processed = computed(() => this.settings()?.enabled === true && this.view() === 'processed');

  constructor() {
    this.api.events().pipe(
      retry({
        delay: () => {
          this.unavailable.set(true);
          this.status.set(null);
          return timer(1500);
        },
      }),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe((event) => {
      this.unavailable.set(false);
      const current = this.status();
      if (current && (event.revision < current.revision || (
        event.revision === current.revision && event.frame_id !== null && current.frame_id !== null
        && event.frame_id < current.frame_id
      ))) {
        return;
      }
      this.status.set(event);
    });
  }

  update(changes: Partial<DetectionSettings>): void {
    const settings = this.settings();
    if (!settings || this.pending()) {
      return;
    }
    this.error.set('');
    this.pending.set(true);
    this.api.configure({ ...settings, ...changes }).pipe(
      timeout(6000),
      takeUntilDestroyed(this.destroyRef),
      finalize(() => this.pending.set(false)),
    ).subscribe({
      next: (event) => {
        const current = this.status();
        if (!current || event.revision > current.revision) {
          this.status.set(event);
        }
        if (changes.enabled !== undefined) {
          this.view.set(changes.enabled ? 'processed' : 'original');
        }
      },
      error: (error: unknown) => {
        const detail: unknown = error instanceof HttpErrorResponse ? error.error?.detail : null;
        this.error.set(typeof detail === 'string' ? detail : 'No se pudo guardar la configuración de detección.');
      },
    });
  }
}
