import { BreakpointObserver } from '@angular/cdk/layout';
import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { MatButtonModule } from '@angular/material/button';
import { MatSidenavModule } from '@angular/material/sidenav';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { map } from 'rxjs';

@Component({
  selector: 'app-root',
  imports: [MatButtonModule, MatSidenavModule, RouterLink, RouterLinkActive, RouterOutlet],
  templateUrl: './app.html',
  styleUrl: './app.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class App {
  protected readonly compact = toSignal(
    inject(BreakpointObserver).observe('(max-width: 760px)').pipe(map(({ matches }) => matches)),
    { initialValue: false },
  );
  protected readonly menuOpen = signal(false);
  protected readonly links = [
    { path: '/dashboard', label: 'Dashboard' },
    { path: '/camaras', label: 'Cámaras' },
    { path: '/dataset', label: 'Dataset e Inteligencia Artificial' },
    { path: '/laboratorio-ia', label: 'Laboratorio de Inteligencia Artificial' },
    { path: '/transacciones', label: 'Transacciones' },
    { path: '/alertas', label: 'Alertas' },
    { path: '/configuracion', label: 'Configuración' },
  ];

  protected toggleMenu(): void {
    this.menuOpen.update((open) => !open);
  }
}
