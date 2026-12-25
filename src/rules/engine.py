"""One camera's behaviour rules: people rules on every processed frame, object rules a few times a second."""
from __future__ import annotations

import datetime as dt
from typing import Mapping

import numpy as np

from src.rules.motion import Movers
from src.rules.objects import StaticObjects
from src.rules.people import Event, PeopleRules
from src.rules.verify import PersonCheck
from src.rules.zones import CameraRules

OBJECT_EVERY_S = 0.2


class BehaviourRules:
    def __init__(self, rules: CameraRules) -> None:
        self.rules = rules
        self.people = PeopleRules(rules)
        self.objects = StaticObjects(rules.left_object_s, rules.removed_object_s, is_person=PersonCheck()) \
            if rules.left_object_s is not None or rules.removed_object_s is not None else None
        self._next_objects = 0.0
        self.movers = Movers() if rules.movers and rules.zones else None

    @property
    def active(self) -> bool:
        return bool(self.rules.zones) or self.objects is not None

    def step(self, t: float, frame: np.ndarray, people: Mapping[str, tuple], clock: dt.datetime | None = None
             ) -> list[Event]:
        """`people`: track ID to box in the frame's pixels."""
        if self.movers is not None:
            people = {**people, **self.movers.step(t, frame, people.values())}
        events = self.people.step(t, people, frame.shape[:2], clock)
        if self.objects is not None and t >= self._next_objects:
            self._next_objects = t + OBJECT_EVERY_S
            events += self.objects.step(t, frame, people.values())
        return events
