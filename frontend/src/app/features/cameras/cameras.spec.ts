import { HttpErrorResponse } from '@angular/common/http';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { BehaviorSubject, NEVER, of, throwError } from 'rxjs';
import { CameraApi, CameraStatus } from './camera-api';
import { Cameras } from './cameras';
import { DetectionApi } from './detection-api';
import { TrackingApi } from './tracking-api';
import { HandsApi } from './hands-api';
import { CashApi } from '../cash/cash-api';
import { provideRouter } from '@angular/router';

describe('Pantalla de cámaras', () => {
  let fixture: ComponentFixture<Cameras>;
  let root: HTMLElement;
  const disconnected: CameraStatus = {
    state: 'disconnected', kind: null, resolution: null, fps: null, error: null,
  };
  const status = new BehaviorSubject(disconnected);
  const connect = vi.fn();
  const disconnect = vi.fn();

  beforeEach(() => {
    status.next(disconnected);
    connect.mockReset();
    disconnect.mockReset().mockReturnValue(of(disconnected));
    TestBed.configureTestingModule({
      imports: [Cameras],
      providers: [{
        provide: CameraApi,
        useValue: {
          status: () => status,
          connect,
          disconnect,
          streamUrl: () => '/api/camera/stream?v=0',
        },
      },
        { provide: DetectionApi, useValue: { events: () => NEVER } },
        { provide: TrackingApi, useValue: { events: () => NEVER } },
        { provide: HandsApi, useValue: { events: () => NEVER } },
        { provide: CashApi, useValue: { messages: () => NEVER } },
        provideRouter([]),
      ],
    });
    fixture = TestBed.createComponent(Cameras);
    fixture.detectChanges();
    root = fixture.nativeElement as HTMLElement;
  });

  function submit(source: string): void {
    const input = root.querySelector('input')!;
    input.value = source;
    input.dispatchEvent(new Event('input', { bubbles: true }));
    root.querySelector('form')!.dispatchEvent(new Event('submit', { cancelable: true }));
    fixture.detectChanges();
  }

  async function waitForLabel(label: string): Promise<void> {
    await vi.waitFor(() => {
      fixture.detectChanges();
      expect(root.querySelector('[role=status]')?.textContent?.trim()).toBe(label);
    });
  }

  it('empieza desconectada con métricas vacías y sin solicitar video', async () => {
    await waitForLabel('Desconectada');
    expect(Array.from(root.querySelectorAll('.readings dd'), (item) => item.textContent?.trim())).toEqual([
      '—', '—', '—',
    ]);
    expect(Array.from(root.querySelectorAll('.metrics dd'), (item) => item.textContent?.trim())).toEqual([
      '—', '—', '—', '—', '—', '—',
    ]);
    expect(root.querySelector('img')).toBeNull();
    expect(root.querySelector<HTMLButtonElement>('.actions button[type=button]')?.disabled).toBe(true);
  });

  it('valida la URL, envía la conexión y muestra únicamente métricas recibidas', async () => {
    connect.mockReturnValue(of({ ...disconnected, state: 'connecting', kind: 'http' }));
    submit('rtsp://192.0.2.10/live');
    expect(root.querySelector('[role=alert]')?.textContent).toContain('URL de video válida');
    expect(connect).not.toHaveBeenCalled();
    submit('http://192.0.2.10:8080/video');
    expect(connect).toHaveBeenCalledWith({ kind: 'http', source: 'http://192.0.2.10:8080/video' });

    status.next({ ...disconnected, state: 'connected', kind: 'http', resolution: { width: 640, height: 480 }, fps: 24.5 });
    await waitForLabel('Conectada');
    expect(root.querySelector('.readings')?.textContent).toContain('640 × 480');
    expect(root.querySelector('.readings')?.textContent).toContain('24.5');
    expect(root.querySelector('img')?.getAttribute('src')).toBe('/api/camera/stream?v=0');

    status.next({ ...disconnected, state: 'reconnecting', kind: 'http', error: 'Sin fotogramas' });
    await waitForLabel('Reconectando');
    expect(root.querySelector('img')).toBeNull();
    expect(root.querySelector('[role=alert]')?.textContent).toContain('Sin fotogramas');

    status.next(disconnected);
    root.querySelector<HTMLButtonElement>('.actions button[type=button]')?.click();
    expect(disconnect).toHaveBeenCalled();
    await waitForLabel('Desconectada');
  });

  it('muestra errores devueltos por FastAPI', () => {
    connect.mockReturnValue(throwError(() => new HttpErrorResponse({
      status: 422, error: { detail: 'Configuración inválida' },
    })));
    submit('http://192.0.2.10/video');
    expect(root.querySelector('[role=alert]')?.textContent).toContain('Configuración inválida');
  });
});
