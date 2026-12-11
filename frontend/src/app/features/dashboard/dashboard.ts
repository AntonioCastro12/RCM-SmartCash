import { ChangeDetectionStrategy, Component } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { RouterLink } from '@angular/router';

@Component({
  imports: [MatButtonModule, RouterLink],
  template: `
    <header class="page-heading"><h1>Dashboard</h1></header>
    <section class="panel">
      <h2>Captura de video</h2>
      <p>Configura una cámara y comprueba la transmisión en vivo.</p>
      <a mat-flat-button routerLink="/camaras">Abrir Cámaras</a>
    </section>
  `,
  styles: ['.panel { max-width: 600px; } p { margin: 8px 0 20px; }'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Dashboard {}
