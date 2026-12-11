from collections import deque
from math import hypot

from .detector import scale
from .models import Gesture, Observation


def distance(a, b) -> float:
    return hypot(a.x - b.x, a.y - b.y)


def classify(hand: Observation) -> tuple[Gesture, float | None]:
    landmarks = hand.landmarks
    palm = scale(hand)
    if distance(landmarks[4], landmarks[8]) / palm < 0.28:
        return "PINCH", 0.8
    extended = 0
    curled = 0
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        first = landmarks[mcp].x - landmarks[pip].x, landmarks[mcp].y - landmarks[pip].y
        last = landmarks[tip].x - landmarks[pip].x, landmarks[tip].y - landmarks[pip].y
        divisor = hypot(*first) * hypot(*last)
        if divisor == 0:
            continue
        cosine = sum(a * b for a, b in zip(first, last)) / divisor
        if cosine < -0.65 and distance(landmarks[0], landmarks[tip]) / palm > 1.15:
            extended += 1
        if cosine > -0.25 or distance(landmarks[0], landmarks[tip]) / palm < 0.9:
            curled += 1
    if extended >= 3:
        return "OPEN_HAND", extended / 4
    if curled >= 3:
        return "CLOSED_HAND", curled / 4
    return "UNKNOWN", None


class GestureHistory:
    def __init__(self):
        self.basic: Gesture = "UNKNOWN"
        self.pending: Gesture = "UNKNOWN"
        self.since = 0.0
        self.repetitions: deque[float] = deque(maxlen=6)
        self.state: Gesture = "UNKNOWN"
        self.confidence: float | None = None
        self.until = 0.0

    def update(self, hand: Observation, now: float) -> tuple[Gesture, float | None]:
        candidate, confidence = classify(hand)
        if candidate != self.pending:
            self.pending = candidate
            self.since = now
        if self.pending != self.basic and now - self.since >= 0.16:
            previous = self.basic
            self.basic = self.pending
            self.state, self.confidence = self.basic, confidence
            if previous == "OPEN_HAND" and candidate in ("CLOSED_HAND", "PINCH"):
                self.state, self.confidence, self.until = "GRASP_CANDIDATE", 0.55, now + 0.4
                if candidate == "PINCH":
                    self.repetitions.append(now)
                    if len(self.repetitions) >= 3 and now - self.repetitions[-3] <= 3.5:
                        self.state, self.confidence = "COUNTING_CANDIDATE", 0.5
            elif previous in ("CLOSED_HAND", "PINCH") and candidate == "OPEN_HAND":
                self.state, self.confidence, self.until = "RELEASE_CANDIDATE", 0.55, now + 0.4
        elif candidate == self.basic and now >= self.until:
            self.state, self.confidence = self.basic, confidence
        return self.state, self.confidence
