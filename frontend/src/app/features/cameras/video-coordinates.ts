import { BoundingBox, VideoPoint } from './tracking-api';

type VideoRect = Pick<DOMRectReadOnly, 'left' | 'top' | 'width' | 'height'>;

/** Map a screen point into a centered object-fit: contain image, excluding its padding. */
export function videoPoint(
  x: number, y: number, rect: VideoRect, videoWidth: number, videoHeight: number,
): VideoPoint | null {
  if (videoWidth <= 0 || videoHeight <= 0 || rect.width <= 0 || rect.height <= 0) {
    return null;
  }
  const scale = Math.min(rect.width / videoWidth, rect.height / videoHeight);
  const px = (x - rect.left - (rect.width - videoWidth * scale) / 2) / scale;
  const py = (y - rect.top - (rect.height - videoHeight * scale) / 2) / scale;
  return px >= 0 && py >= 0 && px < videoWidth && py < videoHeight ? { x: px, y: py } : null;
}

export function contains(box: BoundingBox, point: VideoPoint): boolean {
  return point.x >= box.x1 && point.x <= box.x2 && point.y >= box.y1 && point.y <= box.y2;
}
