"""Save the ordered recipe. Restore previews by replaying it on the original data."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PreprocessStep:
    step_index: int
    step_type: str
    params: dict
    info: dict


class UndoManager:
    def __init__(self, steps=()):
        self._steps = [PreprocessStep(s["index"], s["type"], s["params"], s["info"]) for s in steps]

    def push(self, step_type: str, params: dict, info: dict):
        index = len(self._steps)
        self._steps.append(PreprocessStep(index, step_type, params, info))
        return index

    def undo(self):
        return self._steps.pop()

    @property
    def step_count(self):
        return len(self._steps)

    def steps_as_dicts(self):
        return [{"index": s.step_index, "type": s.step_type, "params": s.params, "info": s.info} for s in self._steps]
