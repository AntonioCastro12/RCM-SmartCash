import { imageBox } from './dataset';

describe('Geometría del etiquetador', () => {
  it('invierte el arrastre y limita el rectángulo a la imagen', () => {
    expect(imageBox({x:190,y:130},{x:-10,y:5},150,100)).toEqual({x1:0,y1:5,x2:150,y2:100});
  });
  it('mantiene coordenadas de origen independientemente del orden del arrastre', () => {
    const a={x:10,y:12}, b={x:60,y:24};
    expect(imageBox(a,b,90,60)).toEqual(imageBox(b,a,90,60));
  });
});
