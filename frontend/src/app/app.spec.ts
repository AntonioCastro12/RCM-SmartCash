import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { RouterTestingHarness } from '@angular/router/testing';
import { App } from './app';
import { routes } from './app.routes';
import { NEVER, of } from 'rxjs';
import { MlApi } from './features/ai-lab/ml-api';
import { CashApi } from './features/cash/cash-api';

describe('Navegación de RCM SmartCash', () => {
  beforeEach(() => TestBed.configureTestingModule({
    imports: [App],
    providers: [provideRouter(routes), provideHttpClient(), provideHttpClientTesting(),
      { provide: CashApi, useValue: {
        base:'/api/cash', messages:()=>NEVER, catalog:()=>of([]), sources:()=>of([]),
        samples:()=>of({total:0,items:[]}), statistics:()=>of(null),
      } },
      { provide: MlApi, useValue: {
        base:'/api/ml', messages:()=>NEVER, mode:()=>of(null), hardware:()=>of(null),
        datasetAudit:()=>of(null), datasetVersions:()=>of({versions:[]}),
        jobs:()=>of({jobs:[]}), models:()=>of({active_model_id:null,models:[]}),
        activeLearning:()=>of({items:[]}),
      } },
    ],
  }));

  it('incluye las siete secciones en la navegación', () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    const links: HTMLAnchorElement[] = Array.from(fixture.nativeElement.querySelectorAll('nav a'));
    expect(links.map((link) => link.textContent?.trim())).toEqual([
      'Dashboard', 'Cámaras', 'Dataset e Inteligencia Artificial',
      'Laboratorio de Inteligencia Artificial', 'Transacciones', 'Alertas', 'Configuración',
    ]);
  });

  it('carga cada ruta y redirige el inicio', async () => {
    const harness = await RouterTestingHarness.create();
    const sections = {
      '/': 'Dashboard', '/camaras': 'Cámaras', '/transacciones': 'Transacciones',
      '/dataset': 'Dataset e Inteligencia Artificial',
      '/laboratorio-ia': 'Laboratorio de Inteligencia Artificial',
      '/alertas': 'Alertas', '/configuracion': 'Configuración',
    };
    for (const [url, heading] of Object.entries(sections)) {
      await harness.navigateByUrl(url);
      expect(harness.routeNativeElement?.querySelector('h1')?.textContent).toBe(heading);
    }
  });
});
