import { ChangeDetectionStrategy, Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormsModule } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatCheckboxModule } from '@angular/material/checkbox';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatSelectModule } from '@angular/material/select';
import { ActivatedRoute } from '@angular/router';
import { finalize, forkJoin, Observable } from 'rxjs';
import { Acquisition, Annotation, Box, CashApi, CatalogItem, ImportReport, Sample, Source, Stats, cashError } from './cash-api';

type Point = {x: number; y: number};
export function imageBox(start: Point, end: Point, width: number, height: number): Box {
  const clip = (value: number, bound: number) => Math.max(0, Math.min(bound, value));
  return {x1:clip(Math.min(start.x,end.x),width),y1:clip(Math.min(start.y,end.y),height),
    x2:clip(Math.max(start.x,end.x),width),y2:clip(Math.max(start.y,end.y),height)};
}

@Component({
  imports: [FormsModule, MatButtonModule, MatCheckboxModule, MatFormFieldModule, MatInputModule, MatSelectModule],
  templateUrl: './dataset.html', styleUrl: './dataset.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Dataset {
  protected readonly api = inject(CashApi);
  private readonly destroy = inject(DestroyRef);
  private readonly route = inject(ActivatedRoute);
  protected readonly catalog = signal<CatalogItem[]>([]);
  protected readonly sources = signal<Source[]>([]);
  protected readonly statistics = signal<Stats | null>(null);
  protected readonly gallery = signal<Sample[]>([]);
  protected readonly total = signal(0);
  protected readonly offset = signal(0);
  protected readonly pendingOnly = signal(false);
  protected readonly sample = signal<Sample | null>(null);
  protected readonly annotations = signal<Annotation[]>([]);
  protected readonly selected = signal<number | null>(null);
  protected readonly draft = signal<Box | null>(null);
  protected readonly zoom = signal(1);
  protected readonly pending = signal(false);
  protected readonly message = signal('');
  protected readonly error = signal('');
  protected readonly report = signal<ImportReport | null>(null);
  protected readonly selectedAnnotation = computed(() => this.annotations()[this.selected() ?? -1]);
  protected meta: Acquisition = {source:'', license:'', split:'train', authorized:false};
  protected archiveFormat = 'auto';
  protected mapping = '';
  protected classId = 'unknown';
  protected side: Annotation['side'] = 'unknown';
  protected replace = false;
  private start: Point | undefined;

  constructor() {
    this.refresh();
    this.api.sources().pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next:sources => this.sources.set(sources), error:error => this.error.set(cashError(error)),
    });
    const id = this.route.snapshot.queryParamMap.get('muestra');
    if (id) {
      this.run(this.api.sample(id), sample => this.open(sample));
    }
  }

  protected refresh(): void {
    forkJoin({
      catalog:this.api.catalog(), gallery:this.api.samples(this.offset(),this.pendingOnly()),
      statistics:this.api.statistics(),
    }).pipe(takeUntilDestroyed(this.destroy)).subscribe({
      next: ({catalog,gallery,statistics}) => {
        this.catalog.set(catalog);
        this.gallery.set(gallery.items);
        this.total.set(gallery.total);
        this.statistics.set(statistics);
      },
      error:error => this.error.set(cashError(error)),
    });
  }

  protected page(change: number): void { this.offset.update(offset => Math.max(0,offset+change)); this.refresh(); }
  protected filter(pendingOnly: boolean): void { this.pendingOnly.set(pendingOnly); this.offset.set(0); this.refresh(); }
  protected name(id: string): string { return this.catalog().find(item => item.id === id)?.name ?? 'Desconocido'; }

  protected acquire(event?: Event, zip = false): void {
    if (!this.meta.authorized || !this.meta.source.trim() || !this.meta.license.trim()) {
      this.error.set('Confirma los permisos y escribe el origen y la licencia.');
      return;
    }
    const input = event?.target as HTMLInputElement | undefined;
    const file = input?.files?.[0];
    if (input) input.value = '';
    if (event && !file) return;
    if (file && zip) {
      let mapping: Record<string,string> = {};
      try {
        if (this.mapping.trim()) {
          const parsed: unknown = JSON.parse(this.mapping);
          if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)
                || !Object.values(parsed).every(value => typeof value === 'string')) throw new Error();
          mapping = parsed as Record<string,string>;
        }
      } catch {
        this.error.set('El mapa de clases debe ser un objeto JSON con etiquetas de texto.');
        return;
      }
      this.run(this.api.archive(file,{acquisition:this.meta,format:this.archiveFormat,mapping}), report => {
        this.report.set(report);
        this.refresh();
      });
    } else {
      this.run(file ? this.api.upload(file,this.meta) : this.api.capture(this.meta), sample => {
        this.open(sample);
        this.refresh();
      });
    }
  }

  protected open(sample: Sample): void {
    this.sample.set(sample);
    this.annotations.set(sample.annotations);
    this.selected.set(null);
    this.zoom.set(1);
    this.replace = false;
    this.draft.set(null);
  }

  protected pointer(event: PointerEvent, stage: HTMLElement, phase: 'start' | 'move' | 'end'): void {
    const sample = this.sample();
    if (!sample || (phase === 'start' && event.button !== 0)) return;
    const bounds = stage.getBoundingClientRect();
    const point = {x:(event.clientX-bounds.left)*sample.width/bounds.width,
      y:(event.clientY-bounds.top)*sample.height/bounds.height};
    if (phase === 'start') {
      stage.setPointerCapture(event.pointerId);
      this.start = point;
      return;
    }
    if (!this.start) return;
    const box = imageBox(this.start, point, sample.width, sample.height);
    if (phase === 'move') {
      this.draft.set(box);
      return;
    }
    this.start = undefined;
    this.draft.set(null);
    if (box.x2-box.x1 < 4 || box.y2-box.y1 < 4) return;
    const i = this.selected();
    if (this.replace && i !== null) {
      this.update(i, {box});
      this.replace = false;
    } else {
      this.annotations.update(items => [...items,
        {class_id:this.classId,box,side:this.side,folded:false,occluded:false,overlapping:false}]);
      this.selected.set(this.annotations().length-1);
    }
  }

  protected cancelPointer(): void { this.start = undefined; this.draft.set(null); }
  protected update(index: number, changes: Partial<Annotation>): void {
    this.annotations.update(items => items.map((item,i) => i === index ? {...item,...changes} : item));
  }
  protected remove(index: number): void {
    this.annotations.update(items => items.filter((_,i) => i !== index));
    this.selected.set(null);
  }
  protected save(approve: boolean): void {
    const sample = this.sample();
    if (!sample) return;
    this.run(this.api.save(sample,this.annotations(),approve), updated => {
      this.sample.set(updated);
      this.message.set(approve ? 'Revisión aprobada.' : 'Anotaciones guardadas.');
      this.refresh();
    });
  }
  protected reject(): void {
    const sample = this.sample();
    if (!sample || !window.confirm('¿Mover esta imagen a rechazadas?')) return;
    this.run(this.api.reject(sample.id), () => { this.sample.set(null); this.refresh(); });
  }
  protected reference(): void {
    const sample = this.sample();
    const index = this.selected();
    if (sample && index !== null) {
      this.run(this.api.reference(sample.id,index), () => { this.message.set('Referencia guardada.'); this.refresh(); });
    }
  }
  protected position(box: Box, sample: Sample): Record<string, string> {
    return {left:box.x1/sample.width*100+'%',top:box.y1/sample.height*100+'%',
      width:(box.x2-box.x1)/sample.width*100+'%',height:(box.y2-box.y1)/sample.height*100+'%'};
  }

  private run<T>(request: Observable<T>, done: (value:T)=>void): void {
    if (this.pending()) return;
    this.pending.set(true); this.error.set(''); this.message.set('');
    request.pipe(takeUntilDestroyed(this.destroy),finalize(()=>this.pending.set(false))).subscribe({
      next:done,error:error=>this.error.set(cashError(error)),
    });
  }
}
