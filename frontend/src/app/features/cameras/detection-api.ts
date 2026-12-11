import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { concatWith, defer, Observable, throwError } from 'rxjs';
import { webSocket } from 'rxjs/webSocket';

export const imageSizes = [320, 416, 512, 640, 768, 960] as const;
export type ImageSize = typeof imageSizes[number];

export interface DetectionSettings {
  enabled: boolean;
  confidence: number;
  image_size: ImageSize;
}

export interface PersonDetection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  detected_at: string;
}

export interface DetectionStatus {
  settings: DetectionSettings;
  revision: number;
  state: 'disabled' | 'waiting_camera' | 'loading' | 'running' | 'error';
  device: 'cpu' | 'cuda' | null;
  frame_id: number | null;
  detected_at: string | null;
  visible_count: number | null;
  people: PersonDetection[];
  inference_fps: number | null;
  processing_ms: number | null;
  error: string | null;
}

@Injectable({ providedIn: 'root' })
export class DetectionApi {
  private readonly http = inject(HttpClient);

  events(): Observable<DetectionStatus> {
    return defer(() => {
      const { protocol, host } = window.location;
      const scheme = protocol === 'https:' ? 'wss:' : 'ws:';
      return webSocket<DetectionStatus>(`${scheme}//${host}/api/detection/ws`).pipe(
        concatWith(throwError(() => new Error('WebSocket cerrado'))),
      );
    });
  }

  configure(settings: DetectionSettings): Observable<DetectionStatus> {
    return this.http.put<DetectionStatus>('/api/detection/settings', settings);
  }
}
