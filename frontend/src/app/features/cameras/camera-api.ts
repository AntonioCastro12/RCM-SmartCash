import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { Observable } from 'rxjs';

export type CameraKind = 'usb' | 'http' | 'rtsp';
export type CameraState = 'disconnected' | 'connecting' | 'connected' | 'reconnecting';
export type CameraConfig =
  | { kind: 'usb'; source: number }
  | { kind: 'http' | 'rtsp'; source: string };

export interface CameraStatus {
  state: CameraState;
  kind: CameraKind | null;
  resolution: { width: number; height: number } | null;
  fps: number | null;
  error: string | null;
}

@Injectable({ providedIn: 'root' })
export class CameraApi {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/camera';

  status(): Observable<CameraStatus> {
    return this.http.get<CameraStatus>(`${this.base}/status`);
  }

  connect(config: CameraConfig): Observable<CameraStatus> {
    return this.http.post<CameraStatus>(`${this.base}/connect`, config);
  }

  disconnect(): Observable<CameraStatus> {
    return this.http.post<CameraStatus>(`${this.base}/disconnect`, null);
  }

  streamUrl(attempt: number): string {
    return `${this.base}/stream?v=${attempt}`;
  }
}
