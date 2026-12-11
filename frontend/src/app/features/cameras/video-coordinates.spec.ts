import { contains, videoPoint } from './video-coordinates';

describe('Selección en el video', () => {
  it('convierte coordenadas y descarta las bandas laterales', () => {
    const rect = { left: 100, top: 20, width: 500, height: 200 };
    expect(videoPoint(350, 120, rect, 640, 480)).toEqual({ x: 320, y: 240 });
    expect(videoPoint(110, 120, rect, 640, 480)).toBeNull();
  });

  it('descarta las bandas horizontales y reconoce los límites de una caja', () => {
    const rect = { left: 10, top: 20, width: 300, height: 300 };
    expect(videoPoint(160, 25, rect, 600, 300)).toBeNull();
    const point = videoPoint(160, 170, rect, 600, 300);
    expect(point).toEqual({ x: 300, y: 150 });
    expect(contains({ x1: 300, x2: 350, y1: 120, y2: 150 }, point!)).toBe(true);
    expect(contains({ x1: 301, x2: 350, y1: 120, y2: 150 }, point!)).toBe(false);
  });
});
