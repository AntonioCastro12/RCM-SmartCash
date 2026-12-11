import { TestBed } from '@angular/core/testing';
import { of, Subject } from 'rxjs';
import { DetectionApi, DetectionStatus } from './detection-api';
import { DetectionMonitor } from './detection-monitor';

describe('DetectionMonitor', () => {
  const initial: DetectionStatus = {
    settings: { enabled: false, confidence: 0.35, image_size: 640 },
    revision: 0, state: 'disabled', device: null, frame_id: null, detected_at: null,
    visible_count: null, people: [], inference_fps: null, processing_ms: null, error: null,
  };
  let events: Subject<DetectionStatus>;
  let monitor: DetectionMonitor;
  const configure = vi.fn();

  beforeEach(() => {
    events = new Subject();
    configure.mockReset();
    TestBed.configureTestingModule({ providers: [
      DetectionMonitor, { provide: DetectionApi, useValue: { events: () => events, configure } },
    ] });
    monitor = TestBed.inject(DetectionMonitor);
    events.next(initial);
  });

  it('activa y desactiva la detección y permite volver al original', () => {
    const enabled: DetectionStatus = {
      ...initial, settings: { ...initial.settings, enabled: true }, revision: 1, state: 'waiting_camera',
    };
    configure.mockReturnValueOnce(of(enabled)).mockReturnValueOnce(of({ ...initial, revision: 2 }));
    monitor.update({ enabled: true });
    expect(configure).toHaveBeenCalledWith(enabled.settings);
    expect(monitor.processed()).toBe(true);
    monitor.view.set('original');
    expect(monitor.processed()).toBe(false);
    monitor.update({ enabled: false });
    expect(monitor.status()?.state).toBe('disabled');
  });

  it('ignora eventos de una configuración anterior y acepta cero personas', () => {
    events.next({
      ...initial, settings: { ...initial.settings, enabled: true }, revision: 1, state: 'running',
      visible_count: 0, device: 'cpu',
    });
    events.next(initial);
    expect(monitor.status()?.visible_count).toBe(0);
    expect(monitor.status()?.device).toBe('cpu');
  });

  it('elimina las métricas cuando se pierde el WebSocket', () => {
    events.error(new Error('cerrado'));
    expect(monitor.status()).toBeNull();
    expect(monitor.unavailable()).toBe(true);
  });
});
