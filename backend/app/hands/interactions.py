from collections import deque
from dataclasses import dataclass
from datetime import datetime
from math import hypot
from uuid import uuid4

from ..tracking_models import Track
from .detector import scale
from .models import Hand, HandEventType, Interaction


@dataclass
class Candidate:
    interaction: Interaction
    changed_at: float
    shortest: float


InteractionChange = tuple[HandEventType, Interaction]


class InteractionEngine:
    def __init__(self):
        self._candidates: dict[tuple[int, int], Candidate] = {}
        self._previous: dict[tuple[int, int], tuple[float, float]] = {}
        self._recent: deque[Interaction] = deque(maxlen=12)

    def end(self, stamp: datetime) -> list[InteractionChange]:
        changes: list[InteractionChange] = []
        for candidate in self._candidates.values():
            self._finish(candidate, "UNCERTAIN", stamp, changes)
        self._candidates.clear()
        self._previous.clear()
        self._recent.clear()
        return changes

    def update(self, hands: tuple[Hand, ...], people: tuple[Track, ...], now: float, stamp: datetime):
        bodies = {person.track_id: person.bounding_box for person in people}
        active = [hand for hand in hands if hand.tracking_status == "active" and hand.person_track_id in bodies]
        employees = [hand for hand in active if hand.is_employee]
        others = [hand for hand in active if not hand.is_employee]
        observed = {}
        changes: list[InteractionChange] = []
        for employee in employees:
            for other in others:
                key = employee.hand_track_id, other.hand_track_id
                if not employee.tracking_session_id or employee.person_track_id == other.person_track_id:
                    continue
                gap = self._gap(employee, other, bodies)
                previous, seen = self._previous.get(key, (gap, now))
                observed[key] = (gap, now)
                candidate = self._candidates.get(key)
                if candidate is None:
                    if gap < 1.9 and previous - gap >= 0.075 and now - seen <= 0.6:
                        interaction = Interaction(
                            interaction_id=str(uuid4()), tracking_session_id=employee.tracking_session_id,
                            employee_track_id=employee.person_track_id, other_track_id=other.person_track_id,
                            employee_hand_id=key[0], other_hand_id=key[1], state="APPROACHING", started_at=stamp,
                        )
                        self._candidates[key] = Candidate(interaction, now, gap)
                        changes.append(("hand_interaction_started", interaction))
                    continue
                candidate.shortest = min(gap, candidate.shortest)
                state = candidate.interaction.state
                elapsed = now - candidate.changed_at
                if state == "APPROACHING" and gap <= 1.1 and elapsed >= 0.1:
                    self._transition(candidate, "PROXIMITY", now)
                elif state == "PROXIMITY" and gap - candidate.shortest > 0.38 and elapsed >= 0.15:
                    self._transition(candidate, "SEPARATING", now)
                elif state == "SEPARATING" and gap >= 1.55 and elapsed >= 0.12:
                    self._finish(candidate, "INTERACTION_COMPLETED", stamp, changes)
                    del self._candidates[key]
                elif elapsed > 2:
                    self._finish(candidate, "UNCERTAIN", stamp, changes)
                    del self._candidates[key]

        for key in list(self._candidates):
            if key not in observed:
                self._finish(self._candidates.pop(key), "UNCERTAIN", stamp, changes)
        self._previous = observed
        return tuple(candidate.interaction for candidate in self._candidates.values()) + tuple(self._recent), changes

    @staticmethod
    def _gap(employee, other, bodies) -> float:
        first, second = bodies[employee.person_track_id], bodies[other.person_track_id]
        head_to_foot = ((first.y2 - first.y1) + (second.y2 - second.y1)) / 2
        size = max((scale(employee) + scale(other)) / 2, head_to_foot * 0.075, 1)
        a, b = employee.center_position, other.center_position
        return hypot(a.x - b.x, a.y - b.y) / size

    @staticmethod
    def _transition(candidate, state, now) -> None:
        candidate.changed_at = now
        candidate.interaction = candidate.interaction.model_copy(update={"state": state})

    def _finish(self, candidate, state, stamp, changes) -> None:
        item = candidate.interaction.model_copy(update={"state": state, "ended_at": stamp})
        self._recent.appendleft(item)
        event = "hand_interaction_completed" if state == "INTERACTION_COMPLETED" else "hand_interaction_uncertain"
        changes.append((event, item))
