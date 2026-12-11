import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { concatWith, defer, Observable, throwError } from 'rxjs';
import { webSocket } from 'rxjs/webSocket';
import { BoundingBox, VideoPoint } from './tracking-api';

export interface HandSettings {
  enabled: boolean;
  show_landmarks: boolean;
  show_trails: boolean;
  strategy: 'roi' | 'hybrid' | 'full';
  target_fps: number;
  detection_threshold: number;
  presence_threshold: number;
  handedness_threshold: number;
  recovery_seconds: number;
  rotation: 0 | 90 | 180 | 270;
  mirrored: boolean;
}
export type Gesture = 'OPEN_HAND' | 'CLOSED_HAND' | 'PINCH' | 'GRASP_CANDIDATE' | 'RELEASE_CANDIDATE'
  | 'HAND_APPROACH' | 'HAND_SEPARATION' | 'COUNTING_CANDIDATE' | 'UNKNOWN';
export type InteractionState = 'IDLE' | 'APPROACHING' | 'PROXIMITY' | 'SEPARATING' | 'INTERACTION_COMPLETED' | 'UNCERTAIN';
export type HandEventType = 'hand_detected' | 'hand_tracking_started' | 'hand_tracking_updated'
  | 'hand_tracking_lost' | 'hand_tracking_recovered' | 'hand_tracking_ended' | 'hand_associated'
  | 'hand_association_uncertain' | 'hand_gesture_changed' | 'hand_interaction_started'
  | 'hand_interaction_completed' | 'hand_interaction_uncertain';
export interface Landmark extends VideoPoint { z: number; }
export interface HandIdentity {
  person_track_id: number | null;
  hand_track_id: number;
  handedness: 'left' | 'right' | 'unknown';
  bounding_box: BoundingBox;
  landmarks: Landmark[];
  center_position: VideoPoint;
  gesture: Gesture;
  gesture_confidence: number | null;
  association_confidence: number | null;
  tracking_status: 'active' | 'lost' | 'ended';
}
export interface Hand extends HandIdentity {
  is_employee: boolean;
  association_status: 'associated' | 'uncertain' | 'unassigned';
  handedness_confidence: number | null;
  velocity_px_s: number | null;
  direction_degrees: number | null;
}
export interface Interaction {
  interaction_id: string;
  tracking_session_id: string;
  employee_track_id: number;
  other_track_id: number;
  employee_hand_id: number;
  other_hand_id: number;
  state: InteractionState;
  started_at: string;
  ended_at: string | null;
}
type EventObservation = { [Field in keyof HandIdentity]?: HandIdentity[Field] | null };
export interface HandEvent extends EventObservation {
  event_id: string;
  event_type: HandEventType;
  timestamp: string;
  camera_id: string;
  tracking_session_id: string | null;
  frame_id: number;
  interaction: Interaction | null;
}
export interface HandStatus {
  settings: HandSettings;
  settings_revision: number;
  state: 'disabled' | 'waiting_video' | 'running' | 'error';
  camera_id: string;
  tracking_session_id: string | null;
  frame_id: number | null;
  timestamp: string | null;
  hands: Hand[];
  interactions: Interaction[];
  fps: number | null;
  inference_ms: number | null;
  device: 'cpu' | null;
  error: string | null;
}
interface Message { status: HandStatus; events: HandEvent[]; }
export interface Sample { sample_id: string; metadata_url: string; }

@Injectable({ providedIn: 'root' })
export class HandsApi {
  private readonly http = inject(HttpClient);

  events(): Observable<Message> {
    return defer(() => {
      const { protocol, host } = window.location;
      const scheme = protocol === 'https:' ? 'wss:' : 'ws:';
      return webSocket<Message>(`${scheme}//${host}/api/hands/ws`).pipe(
        concatWith(throwError(() => new Error('WebSocket cerrado'))),
      );
    });
  }

  configure(settings: HandSettings): Observable<HandStatus> {
    return this.http.put<HandStatus>('/api/hands/settings', settings);
  }

  save(): Observable<Sample> {
    return this.http.post<Sample>('/api/hands/samples', { confirmed: true });
  }
}
