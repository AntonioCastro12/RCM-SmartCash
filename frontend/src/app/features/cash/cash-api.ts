import { HttpClient, HttpErrorResponse, HttpHeaders, HttpParams } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { concatWith, defer, Observable, throwError } from 'rxjs';
import { webSocket } from 'rxjs/webSocket';

export type Split = 'train' | 'val' | 'test';
export interface Box { x1: number; y1: number; x2: number; y2: number; }
export interface Annotation {
  class_id: string; box: Box; side: 'front' | 'back' | 'unknown';
  folded: boolean; occluded: boolean; overlapping: boolean;
}
export interface Acquisition {
  authorized: boolean; source: string; license: string; split: Split; session?: string; specimen?: string;
}
export interface Sample {
  id: string; filename: string; width: number; height: number; annotations: Annotation[];
  status: 'pending' | 'approved' | 'rejected'; revision: number; acquisition: Acquisition;
}
export interface CatalogItem {
  id: string; name: string; cents: number; kind: 'coin' | 'banknote'; family: string;
  variants: {family: string; front: string; back: string; dimensions_mm: number[] | null}[];
  reference: string; image_status: string; visual: string; training_status: string;
}
export interface Source {
  id: string; url: string; content: string; license: string; commercial_use: string; import: string;
}
export interface ImportReport {
  added: number; rejected: number; duplicates: number; classes: Record<string, number>; errors: string[];
}
export interface Stats {
  by_status: Record<string, number>; images_by_class: Record<string, number>;
  approved_images_by_class: Record<string, number>; references: number;
}
export type RecognitionState = 'UNKNOWN' | 'CANDIDATE' | 'RECOGNIZED' | 'LOW_CONFIDENCE' | 'OCCLUDED' | 'REVIEW_REQUIRED';
export interface CashObject {
  object_id: string; box: Box; class_id: string | null; kind: 'banknote' | 'coin' | 'unknown';
  state: RecognitionState; methods: string[]; score: number | null; score_type: string | null;
  hand_track_id: number | null; person_track_id: number | null; association: 'unassigned' | 'nearby' | 'uncertain';
}
export interface CashSettings {
  enabled: boolean; target_fps: number; scope: 'hybrid' | 'hands' | 'full'; ocr_enabled: boolean;
  tiled_inference?: boolean; active_learning_capture?: boolean; inference_imgsz?: 416 | 512 | 640 | 960;
}
export interface CashStatus {
  settings: CashSettings; state: 'disabled' | 'waiting_video' | 'running' | 'error';
  frame_id: number | null; objects: CashObject[]; processing_ms: number | null; fps: number | null;
  references: number; ocr_available: boolean; model_id?: string | null; model_version: string | null; error: string | null;
}
export interface CashMessage {
  status: CashStatus; events: {event_id: string; event_type: string; timestamp: string; class_id?: string}[];
}

export function cashError(error: unknown): string {
  const detail: unknown = error instanceof HttpErrorResponse ? error.error?.detail : null;
  return typeof detail === 'string' ? detail : 'No se pudo completar la solicitud de efectivo.';
}

@Injectable({providedIn: 'root'})
export class CashApi {
  private readonly http = inject(HttpClient);
  readonly base = '/api/cash';

  catalog() { return this.http.get<CatalogItem[]>(this.base + '/catalog'); }
  sources() { return this.http.get<Source[]>(this.base + '/sources'); }
  statistics() { return this.http.get<Stats>(this.base + '/statistics'); }
  samples(offset: number, pending: boolean) {
    return this.http.get<{total: number;items: Sample[]}>(this.base + '/samples', {params: {offset, pending}});
  }
  sample(id: string) { return this.http.get<Sample>(this.base + '/samples/' + id); }
  image(id: string) { return this.base + '/samples/' + id + '/image'; }
  capture(meta: Acquisition) { return this.http.post<Sample>(this.base + '/capture', meta); }
  queue(meta: Acquisition) { return this.http.post<Sample>(this.base + '/review/latest', meta); }
  save(sample: Sample, annotations: Annotation[], approved: boolean) {
    return this.http.put<Sample>(this.base + '/samples/' + sample.id, {revision: sample.revision, annotations, approved});
  }
  reject(id: string) { return this.http.delete<void>(this.base + '/samples/' + id); }
  reference(id: string, index: number) {
    return this.http.post<{reference: string}>(`${this.base}/samples/${id}/references/${index}`, {});
  }
  upload(file: File, acquisition: Acquisition) {
    return this.binary<Sample>('/images',file,{acquisition:JSON.stringify(acquisition),filename:file.name});
  }
  archive(file: File, options: {acquisition: Acquisition; format: string; mapping: Record<string,string>}) {
    return this.binary<ImportReport>('/import',file,{options:JSON.stringify(options)});
  }
  status() { return this.http.get<CashStatus>(this.base + '/status'); }
  configure(settings: CashSettings) { return this.http.put<CashStatus>(this.base + '/settings', settings); }
  messages(): Observable<CashMessage> {
    return defer(() => {
      const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
      return webSocket<CashMessage>(`${scheme}//${location.host}${this.base}/ws`).pipe(
        concatWith(throwError(() => new Error('WebSocket cerrado'))),
      );
    });
  }
  private binary<T>(route: string, file: File, params: Record<string,string>) {
    return this.http.post<T>(this.base + route, file, {
      params: new HttpParams({fromObject:params}),
      headers: new HttpHeaders({'Content-Type':'application/octet-stream'}),
    });
  }
}
