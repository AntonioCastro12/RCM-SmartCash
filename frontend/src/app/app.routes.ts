import { Routes } from '@angular/router';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'dashboard' },
  {
    path: 'dashboard',
    title: 'Dashboard · RCM SmartCash',
    loadComponent: () => import('./features/dashboard/dashboard').then((m) => m.Dashboard),
  },
  {
    path: 'camaras',
    title: 'Cámaras · RCM SmartCash',
    loadComponent: () => import('./features/cameras/cameras').then((m) => m.Cameras),
  },
  {
    path: 'dataset',
    title: 'Dataset e Inteligencia Artificial · RCM SmartCash',
    loadComponent: () => import('./features/cash/dataset').then((m) => m.Dataset),
  },
  {
    path: 'laboratorio-ia',
    title: 'Laboratorio de Inteligencia Artificial · RCM SmartCash',
    loadComponent: () => import('./features/ai-lab/ai-lab').then((m) => m.AiLab),
  },
  {
    path: 'transacciones',
    title: 'Transacciones · RCM SmartCash',
    data: { heading: 'Transacciones', description: 'El registro de transacciones se habilitará en una fase posterior.' },
    loadComponent: () => import('./shared/planned-feature').then((m) => m.PlannedFeature),
  },
  {
    path: 'alertas',
    title: 'Alertas · RCM SmartCash',
    data: { heading: 'Alertas', description: 'Las alertas se habilitarán en una fase posterior.' },
    loadComponent: () => import('./shared/planned-feature').then((m) => m.PlannedFeature),
  },
  {
    path: 'configuracion',
    title: 'Configuración · RCM SmartCash',
    loadComponent: () => import('./features/settings/settings').then((m) => m.Settings),
  },
  { path: '**', redirectTo: 'dashboard' },
];
