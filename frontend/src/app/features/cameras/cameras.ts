import { HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, computed, DestroyRef, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { DecimalPipe } from '@angular/common';
import { FormControl, ReactiveFormsModule } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatButtonToggleModule } from '@angular/material/button-toggle';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatSelectModule } from '@angular/material/select';
import { BehaviorSubject, catchError, EMPTY, exhaustMap, Observable, switchMap, timeout, timer } from 'rxjs';
import { CameraApi, CameraConfig, CameraKind, CameraState, CameraStatus } from './camera-api';
import { DetectionMonitor } from './detection-monitor';
import { DetectionPanel } from './detection-panel';
import { TrackingMonitor } from './tracking-monitor';
import { TrackingPanel } from './tracking-panel';
import { contains, videoPoint } from './video-coordinates';
import { HandsMonitor } from './hands-monitor';
import { HandsPanel } from './hands-panel';
import { CashCamera } from '../cash/cash-camera';

const stateLabels: Record<CameraState, string> = {
  disconnected: 'Desconectada',
  connecting: 'Conectando',
  connected: 'Conectada',
  reconnecting: 'Reconectando',
};

const kindLabels: Record<CameraKind, string> = {
  usb: 'USB', http: 'HTTP', rtsp: 'RTSP',
};

@Component({
  imports: [
    DecimalPipe, ReactiveFormsModule, MatButtonModule, MatButtonToggleModule, MatFormFieldModule,
    MatInputModule, MatSelectModule, DetectionPanel, TrackingPanel, HandsPanel, CashCamera,
  ],
  providers: [DetectionMonitor, TrackingMonitor, HandsMonitor],
  templateUrl: './cameras.html',
  styleUrl: './cameras.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Cameras {
  private readonly api = inject(CameraApi);
  protected readonly detection = inject(DetectionMonitor);
  protected readonly tracking = inject(TrackingMonitor);
  protected readonly hands = inject(HandsMonitor);
  protected readonly selectable = computed(() => !this.hands.visible() && this.detection.processed() && this.tracking.active().length > 0);
  protected readonly videoView = computed(() => this.hands.visible() ? 'hands' : this.detection.processed() ? 'processed' : 'original');
  protected readonly selectionHint = signal('');
  private readonly destroyRef = inject(DestroyRef);
  private readonly polling = new BehaviorSubject(true);
  protected readonly status = signal<CameraStatus | null>(null);
  protected readonly apiUnavailable = signal(false);
  protected readonly pending = signal(false);
  protected readonly actionError = signal('');
  protected readonly inputError = signal('');
  protected readonly kind = signal<CameraKind>('http');
  protected readonly usbIndex = new FormControl<number | null>(0);
  protected readonly url = new FormControl('', { nonNullable: true });
  protected readonly previewFailed = signal(false);
  private readonly previewAttempt = signal(0);
  protected readonly streamUrl = computed(() => {
    if (this.hands.visible()) {
      return `/api/hands/stream?v=${this.previewAttempt()}`;
    }
    return this.detection.processed()
      ? `/api/detection/stream?v=${this.detection.status()?.revision}-${this.previewAttempt()}`
      : this.api.streamUrl(this.previewAttempt());
  });
  protected readonly stateLabel = computed(() => {
    const status = this.status();
    if (status) {
      return stateLabels[status.state];
    }
    return this.apiUnavailable() ? 'Sin conexión con FastAPI' : 'Consultando estado';
  });
  protected readonly sourceLabel = computed(() => {
    const kind = this.status()?.kind;
    return kind ? kindLabels[kind] : '—';
  });

  constructor() {
    this.polling.pipe(
      switchMap((enabled) => enabled ? timer(0, 1000).pipe(
        exhaustMap(() => this.api.status().pipe(
          timeout(4000),
          catchError(() => {
            this.status.set(null);
            this.apiUnavailable.set(true);
            return EMPTY;
          }),
        )),
      ) : EMPTY),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe((status) => {
      this.apiUnavailable.set(false);
      this.status.set(status);
    });
  }

  protected changeKind(kind: CameraKind): void {
    this.kind.set(kind);
    this.inputError.set('');
    this.url.reset();
  }

  protected connect(): void {
    const kind = this.kind();
    if (kind === 'usb') {
      const index = this.usbIndex.value;
      if (index === null || !Number.isSafeInteger(index) || index < 0) {
        this.inputError.set('Escribe un índice USB entero mayor o igual a 0.');
        return;
      }
      this.command(this.api.connect({ kind: 'usb', source: index }));
      return;
    }

    const source = this.url.value.trim();
    const url = URL.parse(source);
    const protocols = kind === 'http' ? ['http:', 'https:'] : ['rtsp:'];
    if (!url?.hostname || !protocols.includes(url.protocol) || /\s/.test(source) || url.port === '0') {
      this.inputError.set('Escribe una URL de video válida para el protocolo seleccionado.');
      return;
    }
    const config: CameraConfig = { kind, source };
    this.command(this.api.connect(config));
  }

  protected disconnect(): void {
    this.command(this.api.disconnect());
  }

  protected changeView(view: 'hands' | 'processed' | 'original'): void {
    this.hands.selectedView.set(view === 'hands');
    if (view !== 'hands') {
      this.detection.view.set(view);
    }
  }

  protected selectFromVideo(event: MouseEvent): void {
    if (!this.selectable() || this.tracking.pending()) {
      return;
    }
    const image = event.currentTarget as HTMLImageElement;
    const tracker = this.tracking.status();
    this.selectionHint.set('');
    if (tracker?.frame_width !== image.naturalWidth || tracker.frame_height !== image.naturalHeight) {
      return;
    }
    const point = videoPoint(event.clientX, event.clientY, image.getBoundingClientRect(),
      image.naturalWidth, image.naturalHeight);
    if (!point) {
      return;
    }
    const matches = this.tracking.active().filter((track) => contains(track.bounding_box, point));
    if (matches.length === 1) {
      this.tracking.select(matches[0]);
    } else if (matches.length > 1) {
      this.selectionHint.set('Hay recuadros superpuestos. Selecciona a la persona en la lista.');
    }
  }

  protected retryPreview(): void {
    if (this.previewFailed()) {
      return;
    }
    this.previewFailed.set(true);
    timer(2000).pipe(takeUntilDestroyed(this.destroyRef)).subscribe(() => {
      this.previewAttempt.update((attempt) => attempt + 1);
      this.previewFailed.set(false);
    });
  }

  private command(request: Observable<CameraStatus>): void {
    if (this.pending()) {
      return;
    }
    this.inputError.set('');
    this.actionError.set('');
    this.pending.set(true);
    this.polling.next(false);
    request.pipe(timeout(6000), takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (status) => {
        this.status.set(status);
        this.apiUnavailable.set(false);
        this.pending.set(false);
        this.polling.next(true);
      },
      error: (error: unknown) => {
        const detail: unknown = error instanceof HttpErrorResponse ? error.error?.detail : null;
        this.actionError.set(typeof detail === 'string' ? detail : 'No se pudo completar la solicitud a FastAPI.');
        this.pending.set(false);
        this.polling.next(true);
      },
    });
  }
}
