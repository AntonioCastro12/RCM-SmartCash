import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { concatWith, defer, Observable, throwError } from 'rxjs';
import { webSocket } from 'rxjs/webSocket';

export interface TrackingSettings {
  enabled: boolean;
  show_trails: boolean;
  recovery_seconds: number;
}

export interface TrackRef {
  camera_id: string;
  tracking_session_id: string;
  track_id: number;
}

export interface VideoPoint { x: number; y: number; }
export interface BoundingBox { x1: number; y1: number; x2: number; y2: number; }

export type TrackState = 'active' | 'lost' | 'ended';
export type TrackingEventType =
  | 'person_detected' | 'person_tracking_started' | 'person_tracking_updated'
  | 'person_tracking_lost' | 'person_tracking_recovered' | 'person_tracking_ended'
  | 'employee_selected' | 'employee_selection_lost' | 'employee_deselected';

export interface TrackObservation extends TrackRef {
  bounding_box: BoundingBox;
  center_position: VideoPoint;
  confidence: number;
  tracking_status: TrackState;
  is_selected_employee: boolean;
}

export interface Track extends TrackObservation {
  first_detected_at: string;
  last_detected_at: string;
  visible_seconds: number;
  trajectory: (VideoPoint | null)[];
}

export interface TrackingEvent extends TrackObservation {
  event_id: string;
  event_type: TrackingEventType;
  timestamp: string;
}

export interface TrackingStatus {
  camera_id: string;
  tracking_session_id: string | null;
  settings: TrackingSettings;
  state: 'disabled' | 'waiting_video' | 'running' | 'error';
  frame_id: number | null;
  frame_width: number | null;
  frame_height: number | null;
  device: 'cpu' | 'cuda' | null;
  tracking_fps: number | null;
  processing_ms: number | null;
  active_count: number | null;
  lost_count: number | null;
  tracks: Track[];
  employee: Track | null;
  error: string | null;
}

interface TrackingMessage { status: TrackingStatus; events: TrackingEvent[]; }

@Injectable({ providedIn: 'root' })
export class TrackingApi {
  private readonly http = inject(HttpClient);
  private readonly base = '/api/tracking';

  events(): Observable<TrackingMessage> {
    return defer(() => {
      const { protocol, host } = window.location;
      const scheme = protocol === 'https:' ? 'wss:' : 'ws:';
      return webSocket<TrackingMessage>(`${scheme}//${host}${this.base}/ws`).pipe(
        concatWith(throwError(() => new Error('WebSocket cerrado'))),
      );
    });
  }

  configure(settings: TrackingSettings): Observable<TrackingStatus> {
    return this.http.put<TrackingStatus>(`${this.base}/settings`, settings);
  }

  select({ camera_id, tracking_session_id, track_id }: TrackRef): Observable<TrackingStatus> {
    return this.http.put<TrackingStatus>(`${this.base}/employee`, { camera_id, tracking_session_id, track_id });
  }

  deselect(): Observable<TrackingStatus> {
    return this.http.delete<TrackingStatus>(`${this.base}/employee`);
  }

  reset(): Observable<TrackingStatus> {
    return this.http.post<TrackingStatus>(`${this.base}/reset`, null);
  }
}
