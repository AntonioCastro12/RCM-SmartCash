import { HttpErrorResponse } from '@angular/common/http';
import { computed, DestroyRef, inject, Injectable, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { finalize, Observable, retry, timeout, timer } from 'rxjs';
import { TrackRef, TrackingApi, TrackingEvent, TrackingSettings, TrackingStatus } from './tracking-api';

@Injectable()
export class TrackingMonitor {
  private readonly api = inject(TrackingApi);
  private readonly destroyRef = inject(DestroyRef);
  readonly status = signal<TrackingStatus | null>(null);
  readonly events = signal<TrackingEvent[]>([]);
  readonly active = computed(() => this.status()?.tracks.filter((track) => track.tracking_status === 'active') ?? []);
  readonly pending = signal(false);
  readonly unavailable = signal(false);
  readonly error = signal('');

  constructor() {
    this.api.events().pipe(
      retry({ delay: () => {
        this.unavailable.set(true);
        this.status.set(null);
        this.events.set([]);
        return timer(1500);
      } }),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe(({ status, events }) => {
      this.unavailable.set(false);
      this.status.set(status);
      if (events.length) {
        this.events.update((history) => {
          const recent = new Map(history.map((event) => [event.event_id, event]));
          for (const event of events) {
            recent.set(event.event_id, event);
          }
          return Array.from(recent.values()).slice(-60);
        });
      }
    });
  }

  update(changes: Partial<TrackingSettings>): void {
    const settings = this.status()?.settings;
    if (settings) {
      this.command(this.api.configure({ ...settings, ...changes }));
    }
  }

  select(reference: TrackRef): void { this.command(this.api.select(reference)); }
  deselect(): void { this.command(this.api.deselect()); }
  reset(): void { this.command(this.api.reset()); }

  private command(request: Observable<TrackingStatus>): void {
    if (this.pending()) {
      return;
    }
    this.error.set('');
    this.pending.set(true);
    request.pipe(
      timeout(6000), takeUntilDestroyed(this.destroyRef), finalize(() => this.pending.set(false)),
    ).subscribe({
      error: (error: unknown) => {
        const detail: unknown = error instanceof HttpErrorResponse ? error.error?.detail : null;
        this.error.set(typeof detail === 'string' ? detail : 'No se pudo actualizar el seguimiento.');
      },
    });
  }
}
