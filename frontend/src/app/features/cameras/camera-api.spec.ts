import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { CameraApi, CameraStatus } from './camera-api';

describe('CameraApi', () => {
  let api: CameraApi;
  let http: HttpTestingController;
  const disconnected: CameraStatus = {
    state: 'disconnected', kind: null, resolution: null, fps: null, error: null,
  };

  beforeEach(() => {
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
    api = TestBed.inject(CameraApi);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('lee el estado de la API', () => {
    api.status().subscribe((status) => expect(status).toEqual(disconnected));
    http.expectOne({ method: 'GET', url: '/api/camera/status' }).flush(disconnected);
  });

  it('envía las tres configuraciones con el tipo de fuente correspondiente', () => {
    const configs = [
      { kind: 'usb', source: 0 },
      { kind: 'http', source: 'http://192.0.2.10:8080/video' },
      { kind: 'rtsp', source: 'rtsp://192.0.2.10/live' },
    ] as const;
    for (const config of configs) {
      api.connect(config).subscribe();
      const request = http.expectOne({ method: 'POST', url: '/api/camera/connect' });
      expect(request.request.body).toEqual(config);
      request.flush({ ...disconnected, state: 'connecting', kind: config.kind });
    }
  });

  it('desconecta y construye la URL relativa para reabrir el MJPEG', () => {
    api.disconnect().subscribe();
    http.expectOne({ method: 'POST', url: '/api/camera/disconnect' }).flush(disconnected);
    expect(api.streamUrl(2)).toBe('/api/camera/stream?v=2');
  });
});
