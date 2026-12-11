from dataclasses import dataclass
from math import atan2, degrees, hypot

from ..tracking_models import Track
from .association import associate
from .detector import observation, scale
from .gestures import GestureHistory
from .models import Hand, HandEventType, Landmark, Observation


@dataclass
class Record:
    hand: Hand
    last_seen: float
    last_update: float
    owner: int | None
    candidate: int | None
    confirmations: int
    motion: tuple[float, float]
    gestures: GestureHistory


Change = tuple[HandEventType, Hand]


class HandTracker:
    def __init__(self):
        self._tracks: dict[int, Record] = {}
        self._next_id = 0

    def end(self) -> list[Change]:
        changes = [("hand_tracking_ended", record.hand.model_copy(update={"tracking_status": "ended"}))
                   for record in self._tracks.values()]
        self._tracks.clear()
        return changes

    def update(
        self, observations: tuple[Observation, ...], people: tuple[Track, ...], now: float,
        recovery: float, camera_id: str, session: str | None,
    ) -> tuple[tuple[Hand, ...], list[Change]]:
        changes: list[Change] = []
        for track_id, record in list(self._tracks.items()):
            if now - record.last_seen >= recovery:
                changes.append(("hand_tracking_ended", record.hand.model_copy(update={"tracking_status": "ended"})))
                del self._tracks[track_id]

        # Match only mutual, sufficiently distinct candidates. A crossing can yield temporary losses.
        by_hand: dict[int, list[tuple[float, int]]] = {}
        by_track: dict[int, list[tuple[float, int]]] = {}
        for index, hand in enumerate(observations):
            for track_id, record in self._tracks.items():
                cost = self._cost(hand, record, now)
                if cost is not None:
                    by_hand.setdefault(index, []).append((cost, track_id))
                    by_track.setdefault(track_id, []).append((cost, index))
        for candidates in (*by_hand.values(), *by_track.values()):
            candidates.sort()
        visible = set()
        for index, entry in enumerate(observations):
            candidates = by_hand.get(index, [])
            track_id = None
            if candidates:
                best = candidates[0][1]
                reverse = by_track[best]
                if (reverse[0][1] == index and self._distinct(candidates) and self._distinct(reverse)):
                    track_id = best
                else:
                    # Suppress an ambiguous duplicate while the existing IDs can still recover.
                    continue
            if track_id is None:
                self._next_id += 1
                track_id = self._next_id
            visible.add(track_id)
            self._observe(track_id, entry, people, now, camera_id, session, changes)

        for track_id, record in self._tracks.items():
            if track_id not in visible and record.hand.tracking_status == "active":
                record.hand = record.hand.model_copy(update={"tracking_status": "lost"})
                changes.append(("hand_tracking_lost", record.hand))
        return tuple(record.hand for record in self._tracks.values()), changes

    @staticmethod
    def _distinct(candidates: list[tuple[float, int]]) -> bool:
        return len(candidates) == 1 or candidates[1][0] - candidates[0][0] > 0.20

    @staticmethod
    def _cost(hand: Observation, record: Record, now: float) -> float | None:
        previous = record.hand
        delta = min(0.2, now - record.last_seen)
        x = previous.center_position.x + record.motion[0] * delta
        y = previous.center_position.y + record.motion[1] * delta
        size = max(scale(hand), scale(previous))
        distance = hypot(x - hand.center_position.x, y - hand.center_position.y) / size
        changed_side = (
            hand.handedness != "unknown" and previous.handedness != "unknown"
            and hand.handedness != previous.handedness
        )
        cost = distance + (0.65 if changed_side else 0)
        return cost if cost < min(3.0, 1.55 + 1.8 * (now - record.last_seen)) else None

    def _observe(self, track_id, entry, people, now, camera_id, session, changes) -> None:
        prior = self._tracks.get(track_id)
        owner, state, score = associate(entry, people, prior.owner if prior else None)
        repeats = prior.confirmations + 1 if prior and prior.candidate == owner else 1
        proposed = owner
        if owner is not None and repeats < 2 and (prior is None or prior.owner != owner):
            owner, state, score = None, "uncertain", None
        held_owner = prior.owner if prior and prior.owner is not None else owner
        history = prior.gestures if prior else GestureHistory()
        speed = direction = None
        motion = (0.0, 0.0)
        trajectory = ()
        if prior:
            old = prior.hand
            trajectory = old.trajectory
            if old.tracking_status == "lost":
                trajectory += (None,)
            elif now > prior.last_seen:
                points = tuple(Landmark(
                    x=a.x * 0.35 + b.x * 0.65, y=a.y * 0.35 + b.y * 0.65, z=a.z * 0.35 + b.z * 0.65,
                ) for a, b in zip(old.landmarks, entry.landmarks))
                entry = observation(points, entry.handedness, entry.handedness_confidence)
                dt = now - prior.last_seen
                dx = (entry.center_position.x - old.center_position.x) / dt
                dy = (entry.center_position.y - old.center_position.y) / dt
                motion = (prior.motion[0] * 0.35 + dx * 0.65, prior.motion[1] * 0.35 + dy * 0.65)
                speed = round(hypot(*motion), 1)
                direction = round(degrees(atan2(motion[1], motion[0])) % 360, 1) if speed > 0 else None
        gesture, certainty = history.update(entry, now)
        hand = Hand(
            **entry.model_dump(), camera_id=camera_id, tracking_session_id=session, person_track_id=owner,
            hand_track_id=track_id, association_confidence=score, association_status=state,
            is_employee=any(person.track_id == owner and person.is_selected_employee for person in people),
            velocity_px_s=speed, direction_degrees=direction, gesture=gesture, gesture_confidence=certainty,
            trajectory=(*trajectory, entry.center_position)[-24:],
        )
        last_update = now if prior is None else prior.last_update
        if prior is None:
            changes.extend((("hand_detected", hand), ("hand_tracking_started", hand)))
        else:
            if prior.hand.tracking_status == "lost":
                changes.append(("hand_tracking_recovered", hand))
            if now - last_update >= 1:
                changes.append(("hand_tracking_updated", hand))
                last_update = now
        if (prior is None or prior.hand.association_status != state or prior.hand.person_track_id != owner):
            if state != "unassigned":
                changes.append(("hand_associated" if owner else "hand_association_uncertain", hand))
        if (prior is None and gesture != "UNKNOWN") or (prior is not None and prior.hand.gesture != gesture):
            changes.append(("hand_gesture_changed", hand))
        self._tracks[track_id] = Record(hand, now, last_update, held_owner, proposed, repeats, motion, history)
