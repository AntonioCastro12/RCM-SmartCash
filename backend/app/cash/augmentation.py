from random import Random

import cv2
import numpy as np

from .models import Annotation, Box


def augment(frame: np.ndarray, labels: list[Annotation], seed: int):
    rng = Random(seed)
    height, width = frame.shape[:2]
    if min(height, width) < 24:
        return frame, labels
    transform = cv2.getRotationMatrix2D((width/2, height/2), rng.uniform(-13,13), rng.uniform(0.83,1.05))
    matrix = np.vstack([transform, [rng.uniform(-.025,.025)/width, rng.uniform(-.025,.025)/height,1]])
    background = tuple(rng.randint(35,195) for _ in range(3))
    image = cv2.warpPerspective(frame, matrix, (width,height), borderValue=background)
    image = np.clip(image.astype(np.float32)*rng.uniform(.84,1.16)+rng.uniform(-15,15),0,255)
    if seed%3 == 0:
        image[:, :width//3] *= 0.78
    noise = np.random.default_rng(seed).normal(0,rng.uniform(1,4),image.shape[:2])[...,None]
    image = np.clip(image+noise,0,255).astype(np.uint8)
    if seed%2:
        kernel = np.ones((1,5),dtype=np.float32)/5
        image = cv2.filter2D(image,-1,kernel)
    else:
        image = cv2.GaussianBlur(image,(3,3),0)
    new = []
    obstruction = None
    if seed%4 == 0:
        x, y = rng.randint(0,width-1), rng.randint(0,height-1)
        obstruction = (x, y, min(width,x+width//8), min(height,y+height//8))
        image[obstruction[1]:obstruction[3],obstruction[0]:obstruction[2]] = background
    for item in labels:
        box = item.box
        points = np.float32([[box.x1,box.y1],[box.x2,box.y1],[box.x2,box.y2],[box.x1,box.y2]])
        quad = cv2.perspectiveTransform(points[None,...],matrix)[0]
        lo, hi = quad.min(axis=0), quad.max(axis=0)
        x1,y1,x2,y2=(max(0,float(lo[0])),max(0,float(lo[1])),min(width,float(hi[0])),min(height,float(hi[1])))
        if x2-x1 < 4 or y2-y1 < 4 or (x2-x1)*(y2-y1) < 0.45*(hi[0]-lo[0])*(hi[1]-lo[1]):
            continue
        occlusion = bool(obstruction and x1<obstruction[2] and x2>obstruction[0]
                         and y1<obstruction[3] and y2>obstruction[1])
        new.append(item.model_copy(update={
            "box": Box(x1=x1,y1=y1,x2=x2,y2=y2),
            "occluded": bool(item.occluded or occlusion or lo[0]<0 or lo[1]<0 or hi[0]>width or hi[1]>height),
        }))
    ok, jpeg = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY, rng.randint(70,92)])
    return (cv2.imdecode(jpeg,cv2.IMREAD_COLOR) if ok else image), new
