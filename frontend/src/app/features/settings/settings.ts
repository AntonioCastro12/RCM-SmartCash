import { ChangeDetectionStrategy, Component } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { RouterLink } from '@angular/router';

@Component({
  imports: [MatButtonModule, RouterLink],
  template: `
    <header class="page-heading"><h1>Configuración</h1></header>
    <section class="panel">
      <h2>Fuente de video</h2>
      <p>Gestiona el índice USB o la dirección de red de la cámara activa.</p>
      <a mat-flat-button routerLink="/camaras">Configurar cámara</a>
    </section>
  `,
  styles: ['.panel { max-width: 600px; } p { margin: 8px 0 20px; }'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Settings {}
