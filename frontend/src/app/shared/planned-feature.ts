import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { ActivatedRoute } from '@angular/router';
import { map } from 'rxjs';

@Component({
  template: `
    <header class="page-heading"><h1>{{ page()?.heading }}</h1></header>
    <section class="panel"><p>{{ page()?.description }}</p></section>
  `,
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PlannedFeature {
  protected readonly page = toSignal(inject(ActivatedRoute).data.pipe(
    map((data) => ({ heading: String(data['heading']), description: String(data['description']) })),
  ));
}
