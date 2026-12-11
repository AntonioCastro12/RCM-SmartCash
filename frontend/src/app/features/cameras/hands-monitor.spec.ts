import { TestBed } from '@angular/core/testing';
import { of, Subject } from 'rxjs';
import { HandStatus, HandsApi } from './hands-api';
import { HandsMonitor } from './hands-monitor';

describe('HandsMonitor', () => {
  it('activa la vista y guarda muestras únicamente por una acción explícita', () => {
    const stream = new Subject<{status: HandStatus; events: []}>();
    const save = vi.fn(() => of({ sample_id: 'local', metadata_url: '/api/hands/samples/local/metadata' }));
    const status: HandStatus = {
      state: 'disabled', settings_revision: 0, camera_id: 'camera-1', tracking_session_id: null, frame_id: null,
      timestamp: null, hands: [], interactions: [], fps: null, inference_ms: null, device: null, error: null,
      settings: { enabled: false, show_landmarks: true, show_trails: false, strategy: 'hybrid', target_fps: 8,
        detection_threshold: 0.45, presence_threshold: 0.45, handedness_threshold: 0.65,
        recovery_seconds: 0.75, rotation: 0, mirrored: false },
    };
    const active: HandStatus = {
      ...status, state: 'waiting_video', settings_revision: 1, settings: { ...status.settings, enabled: true },
    };
    const configure = vi.fn(() => of(active));
    TestBed.configureTestingModule({ providers: [
      HandsMonitor, { provide: HandsApi, useValue: { events: () => stream, configure, save } },
    ] });
    const monitor = TestBed.inject(HandsMonitor);
    stream.next({ status, events: [] });
    monitor.update({ enabled: true });
    expect(configure).toHaveBeenCalledWith(active.settings);
    stream.next({ status, events: [] });
    expect(monitor.visible()).toBe(true);
    stream.next({ status: active, events: [] });
    expect(monitor.visible()).toBe(true);
    expect(save).not.toHaveBeenCalled();
    monitor.save();
    expect(save).toHaveBeenCalledTimes(1);
    expect(monitor.saved()?.sample_id).toBe('local');
  });
});
