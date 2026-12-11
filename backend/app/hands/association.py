from math import hypot

from ..tracking_models import Track
from .models import Observation


def associate(hand: Observation, people: tuple[Track, ...], previous: int | None):
    wrist = hand.landmarks[0]
    center = hand.center_position
    candidates = []
    for person in people:
        if person.tracking_status != "active":
            continue
        body = person.bounding_box
        height = max(1, body.y2 - body.y1)
        width = max(1, body.x2 - body.x1)
        shoulder_y = body.y1 + 0.28 * height
        reach_y = min(body.y1 + 0.72 * height, max(shoulder_y, wrist.y))
        # Wrist proximity to either side of the upper body, supported by reach and continuity.
        cost = min(hypot(wrist.x - side, wrist.y - reach_y) / height
                   for side in (body.x1 + 0.18 * width, body.x2 - 0.18 * width))
        cost += 0.20 * hypot(center.x - person.center_position.x, center.y - reach_y) / height
        candidates.append((cost, person.track_id))
    if not candidates:
        return None, "unassigned", None
    candidates.sort()
    cost, owner = candidates[0]
    if cost > 0.62:
        return None, "uncertain", None
    margin = candidates[1][0] - cost if len(candidates) > 1 else 0.35
    if margin < (0.08 if owner == previous else 0.14) or (previous is not None and owner != previous):
        return None, "uncertain", None
    return owner, "associated", round(min(0.98, 0.45 + margin - cost * 0.35), 2)
