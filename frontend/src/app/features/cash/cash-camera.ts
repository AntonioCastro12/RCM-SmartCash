import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormsModule } from '@angular/forms';
import { MatButtonModule } from '@angular/material/button';
import { MatCheckboxModule } from '@angular/material/checkbox';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatSelectModule } from '@angular/material/select';
import { MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS, MatSlideToggleModule } from '@angular/material/slide-toggle';
import { Router } from '@angular/router';
import { finalize, retry, timer } from 'rxjs';
import { Acquisition, CashApi, CashSettings, CashStatus, cashError } from './cash-api';

@Component({
  selector: 'app-cash-camera',
  imports: [DecimalPipe,FormsModule,MatButtonModule,MatCheckboxModule,MatFormFieldModule,MatInputModule,
    MatSelectModule,MatSlideToggleModule],
  providers:[{provide:MAT_SLIDE_TOGGLE_DEFAULT_OPTIONS,useValue:{disableToggleValue:true}}],
  templateUrl:'./cash-camera.html',styleUrl:'./cash-camera.scss',
  changeDetection:ChangeDetectionStrategy.OnPush,
})
export class CashCamera {
  protected readonly api = inject(CashApi);
  private readonly destroy = inject(DestroyRef);
  private readonly router = inject(Router);
  protected readonly status = signal<CashStatus | null>(null);
  protected readonly error = signal('');
  protected readonly pending = signal(false);
  protected readonly active = computed(() => this.status()?.state === 'running');
  protected meta: Acquisition = {authorized:false,source:'',license:'',split:'train'};

  constructor() {
    this.api.messages().pipe(
      retry({delay:()=>{this.status.set(null); return timer(1500);}}), takeUntilDestroyed(this.destroy),
    ).subscribe(message=>this.status.set(message.status));
  }
  protected update(changes: Partial<CashSettings>): void {
    const settings = this.status()?.settings;
    if (!settings || this.pending()) return;
    this.pending.set(true);
    this.error.set('');
    this.api.configure({...settings,...changes}).pipe(
      takeUntilDestroyed(this.destroy),finalize(()=>this.pending.set(false)),
    ).subscribe({error:error=>this.error.set(cashError(error))});
  }
  protected queue(): void {
    if (!this.meta.authorized || !this.meta.source.trim() || !this.meta.license.trim()) {
      this.error.set('Confirma los permisos y registra el origen y la licencia.');
      return;
    }
    this.pending.set(true); this.error.set('');
    this.api.queue(this.meta).pipe(takeUntilDestroyed(this.destroy),finalize(()=>this.pending.set(false))).subscribe({
      next:sample=>void this.router.navigate(['/dataset'],{queryParams:{muestra:sample.id}}),
      error:error=>this.error.set(cashError(error)),
    });
  }
  protected label(classId: string | null): string {
    if (!classId) return 'Denominación desconocida';
    const [kind,value] = classId.split('_');
    return kind === 'banknote' ? `Billete de $${value}`
      : value.startsWith('0') ? `Moneda de ${Number(value)} centavos` : `Moneda de $${value}`;
  }
}
