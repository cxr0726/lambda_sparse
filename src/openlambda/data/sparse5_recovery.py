"""Segment selection on the original, uncut 50 Hz Sparse5 time axis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

MIN_TEACHER_STEPS = 5
LOCKED = 10
EXECUTE = 25
# The four-point endpoint blend reaches weight one at offset 10+3.
FIRST_FULL = LOCKED + 3
COMMIT_END = LOCKED + EXECUTE


@dataclass(frozen=True)
class SamplingWeights:
    teacher_weight: float = 3.0
    handback_weight: float = 2.0
    continuation_weight: float = 1.0
    grip_weight: float = 2.5
    idle_weight: float = 0.2
    handback_window: int = 25
    grip_window: int = 25

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name.endswith("_window"):
                if type(value) is not int or value < 0:
                    raise ValueError(f"{field.name} must be a nonnegative frame count.")
            elif type(value) not in (int, float) or not 0 < value < float("inf"):
                raise ValueError(f"{field.name} must be a finite positive weight.")


def _repair_spans(item, end):
    """Accept a single takeover/handback or ordered half-open teacher spans."""
    raw = item.get("repair_spans")
    if "repair_spans" not in item and "takeover_t" in item:
        hb = item.get("handback_t")
        raw = [(item["takeover_t"], end if hb is None else hb)]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("Recovery requires nonempty repair_spans or a takeover_t.")
    spans = []
    previous = 0
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid repair span: {pair!r}.")
        a, b = pair
        if type(a) is not int or type(b) is not int or not previous <= a < b <= end:
            raise ValueError(
                f"Unordered, overlapping or out-of-range repair span: {pair!r}."
            )
        if b - a < MIN_TEACHER_STEPS:
            raise ValueError(
                f"Teacher span must have at least {MIN_TEACHER_STEPS} ticks."
            )
        spans.append((a, b))
        previous = b

    # Multi-repair files may retain the first takeover/handback as legacy aliases.
    a, b = spans[0]
    if "takeover_t" in item and item["takeover_t"] != a:
        raise ValueError("takeover_t disagrees with the first repair span.")
    if (
        "handback_t" in item
        and item["handback_t"] != b
        and not (item["handback_t"] is None and b == end)
    ):
        raise ValueError("handback_t disagrees with the first repair span.")
    if "terminal" in item and item["terminal"] is not (previous == end):
        raise ValueError(
            "terminal must match whether the last teacher ends at training_length."
        )
    if "segments" in item:
        segments = item["segments"]
        if not isinstance(segments, list) or len(segments) != len(spans):
            raise ValueError("Expected one segment per repair span.")
        for segment, (a, b) in zip(segments, spans, strict=True):
            if (
                not isinstance(segment, Mapping)
                or segment.get("takeover_t") != a
                or segment.get("handback_t") not in ((b, None) if b == end else (b,))
                or segment.get("terminal", False) is not (b == end)
            ):
                raise ValueError("Segment boundaries disagree with repair_spans.")
    return tuple(spans)


def _events(positions, hands, weights, cfg):
    """Limit event windows to this owner, excluding adjacent discarded commands."""
    finger_step = np.abs(np.diff(hands, axis=0)).max(axis=1)
    move = np.abs(np.diff(positions, axis=0)).max(axis=(1, 2))
    # The first row has no predecessor owned by this controller.
    weights[1:][(move < 1e-3) & (finger_step < 1e-3)] *= cfg.idle_weight
    near = np.zeros(len(weights), dtype=bool)
    for tick in np.flatnonzero(finger_step > 0.05) + 1:
        near[max(0, tick - cfg.grip_window) : tick + cfg.grip_window + 1] = True
    weights[near] *= cfg.grip_weight


@dataclass(frozen=True)
class RegraspEntry:
    """Extra observations after physical confirmation, before pure teacher control."""

    starts: range
    teacher: int
    opened: int
    handback: int
    share: float

    @classmethod
    def from_segment(cls, item, segment, span, share):
        a, b = span
        fork = segment.get("fork_t")
        opened = segment.get("reopen_t")  # Actual hand, not the command crossing.
        close = segment.get("first_close_t")
        again = segment.get("reclose_t")
        if not (
            item.get("source_execute") == EXECUTE
            and segment.get("stage_id") == "apple"
            and segment.get("supervision_t") == a
            and all(type(t) is int for t in (close, fork, opened, again))
            and 0 <= close < fork <= a - FIRST_FULL
            and a == fork + LOCKED + 8
            and a < opened < again < b
            and segment.get("handback_t") == b
        ):
            raise ValueError("Expected confirmed 50/25 post-miss repair with 10+8 protected ticks.")
        return cls(range(fork, a - FIRST_FULL + 1), a, opened, b, share)

    def redistribute(self, weights, hand):
        """Keep the mass of this teacher span and every other controller unchanged."""
        a, stop = self.teacher, self.handback - MIN_TEACHER_STEPS + 1
        right = hand[a : self.opened + 1, 1]
        crossing = np.flatnonzero(right < 0.5)
        if (
            not len(crossing) or crossing[0] == 0
            or a + crossing[0] - self.starts.start >= EXECUTE
            or np.any(right[crossing[0] :] >= 0.5)
            or self.opened >= stop
        ):
            raise ValueError("Reopening command is missing or outside the first executable interval.")
        total = weights[a:stop].sum()
        ordinary = weights[self.opened : stop]
        ordinary *= (1 - self.share) * total / ordinary.sum()
        weights[self.starts.start : self.starts.stop] = total * self.share / len(self.starts)


@dataclass(frozen=True)
class SelectiveTimeline:
    """target_end[i] is the first excluded action, or zero for a forbidden start."""

    spans: tuple[tuple[int, int], ...]
    end: int
    target_end: np.ndarray
    entry: RegraspEntry | None = None

    @classmethod
    def from_metadata(
        cls, meta: Mapping[str, Any], item: Mapping[str, Any]
    ) -> SelectiveTimeline | None:
        for key in ("sparse5_recovery", "sparse5_event_weighting"):
            if key in meta and not isinstance(meta[key], bool):
                raise TypeError(f"{key} must be boolean.")
        recovery = meta.get("sparse5_recovery", False) or any(
            k in item
            for k in ("repair_spans", "takeover_t", "handback_t", "training_length")
        )
        if not recovery and not meta.get("sparse5_event_weighting"):
            return None
        n = item["length"]
        end = item.get("training_length", n)
        if type(n) is not int or type(end) is not int or not 0 < end <= n:
            raise ValueError("Expected 0 < training_length <= length.")
        spans = _repair_spans(item, end) if recovery else ()
        targets = np.zeros(n, dtype=np.int64)
        for a, b in spans:
            # A start exactly five ticks before handback is still valid.
            targets[a : b - MIN_TEACHER_STEPS + 1] = b
        last = spans[-1][1] if spans else 0
        targets[last:end] = end
        if (
            "valid_sample_indices" in item
            and item["valid_sample_indices"] != np.flatnonzero(targets).tolist()
        ):
            raise ValueError(
                "valid_sample_indices disagree with the Sparse5 supervision spans."
            )
        # Validate the unmodified export first. Only the training reader may add
        # observation starts. The physical teacher/handback boundaries never move.
        entry = None
        share = meta.get("_regrasp_entry_share", 0.0)
        if share:
            for i, segment in enumerate(item.get("segments", ())):
                if segment.get("rung") != "post_miss":
                    continue
                if i != 0:
                    raise ValueError("A post-miss entry must be the first repair.")
                entry = RegraspEntry.from_segment(item, segment, spans[i], share)
                # Exclude old starts during reopening: these would teach opening
                # at locked indices. Resume ordinary starts once the hand is open.
                targets[entry.teacher : entry.opened] = 0
                for t in entry.starts:
                    targets[t] = min(entry.handback, t + COMMIT_END)
        return cls(spans, end, targets, entry)

    def first_target(self, index: int) -> int:
        if self.entry is not None and index in self.entry.starts:
            return self.entry.teacher
        return index

    def stop(self, index: int) -> int:
        if not 0 <= index < len(self.target_end):
            raise IndexError("Sparse5 start outside episode.")
        stop = int(self.target_end[index])
        if not stop:
            raise ValueError(
                f"Forbidden Sparse5 start {index}: drift, intermediate student, short repair tail or preview."
            )
        return stop

    def distribution(self, cmd, hand, cfg: SamplingWeights):
        """Return absolute start ticks and normalized probabilities within this episode."""
        if cmd.shape != (len(self.target_end), 6, 7) or hand.shape != (
            len(self.target_end),
            2,
        ):
            raise ValueError(
                "Sparse5 command shape or length disagrees with episode metadata."
            )
        if not np.isfinite(cmd).all() or not np.all((hand >= 0.0) & (hand <= 1.0)):
            raise ValueError("Invalid Sparse5 frames or hand commands.")
        weights = np.ones(self.end, dtype=np.float64)
        for a, b in self.spans:
            weights[a:b] = cfg.teacher_weight
            _events(cmd[a:b, :, :3], hand[a:b], weights[a:b], cfg)
        last = self.spans[-1][1] if self.spans else 0
        if last < self.end:
            if self.spans:
                weights[last:] = cfg.continuation_weight
                weights[last : last + cfg.handback_window] = cfg.handback_weight
            _events(
                cmd[last : self.end, :, :3], hand[last : self.end], weights[last:], cfg
            )
        if self.entry is not None:
            self.entry.redistribute(weights, hand)
        starts = np.flatnonzero(self.target_end)
        selected = weights[starts]
        mass = selected.sum()
        if not 0 < mass < float("inf"):
            raise ValueError("No finite sampling mass in episode.")
        return starts, selected / mass
