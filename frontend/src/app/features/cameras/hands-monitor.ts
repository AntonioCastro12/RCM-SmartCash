import { HttpErrorResponse } from '@angular/common/http';
import { computed, DestroyRef, inject, Injectable, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { finalize, Observable, retry, timeout, timer } from 'rxjs';
import { HandEvent, HandSettings, HandStatus, HandsApi, Sample } from './hands-api';

@Injectable()
export class HandsMonitor {
  private readonly api = inject(HandsApi);
  private readonly destroy = inject(DestroyRef);
  readonly status = signal<HandStatus | null>(null);
  readonly events = signal<HandEvent[]>([]);
  readonly pending = signal(false);
  readonly unavailable = signal(false);
  readonly error = signal('');
  readonly saved = signal<Sample | null>(null);
  readonly selectedView = signal(false);
  readonly visible = computed(() => this.selectedView() && this.status()?.settings.enabled === true);
  readonly active = computed(() => this.status()?.hands.filter((hand) => hand.tracking_status === 'active') ?? []);

  constructor() {
    this.api.events().pipe(
      retry({ delay: () => {
        this.status.set(null);
        this.events.set([]);
        this.unavailable.set(true);
        return timer(1500);
      } }),
      takeUntilDestroyed(this.destroy),
    ).subscribe(({ status, events }) => {
      this.unavailable.set(false);
      this.accept(status);
      if (events.length) {
        this.events.update((history) => [...history, ...events].slice(-50));
      }
    });
  }

  update(changes: Partial<HandSettings>): void {
    const settings = this.status()?.settings;
    if (settings) {
      this.command(this.api.configure({ ...settings, ...changes }), (status) => {
        this.accept(status);
        if (changes.enabled !== undefined) {
          this.selectedView.set(changes.enabled);
        }
      });
    }
  }

  save(): void {
    this.saved.set(null);
    this.command(this.api.save(), (sample) => this.saved.set(sample));
  }

  private accept(status: HandStatus): void {
    const current = this.status();
    if (!current || status.settings_revision >= current.settings_revision) {
      this.status.set(status);
    }
  }

  private command<T>(request: Observable<T>, done: (value: T) => void): void {
    if (this.pending()) {
      return;
    }
    this.error.set('');
    this.pending.set(true);
    request.pipe(timeout(8000), takeUntilDestroyed(this.destroy), finalize(() => this.pending.set(false))).subscribe({
      next: done,
      error: (error: unknown) => {
        const detail: unknown = error instanceof HttpErrorResponse ? error.error?.detail : null;
        this.error.set(typeof detail === 'string' ? detail : 'No se pudo completar la solicitud de manos.');
      },
    });
  }
}
