"""Replay buffer decisions against the published forecast."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
from zoneinfo import ZoneInfo

from decision import BufferPolicy


PACIFIC = ZoneInfo("America/Los_Angeles")


@dataclass(frozen=True)
class Hour:
    start: datetime
    forecast_mw: float
    actual_mw: float

    @property
    def error_mw(self) -> float:
        return self.actual_mw - self.forecast_mw


@dataclass(frozen=True)
class ScoredHour:
    hour: Hour
    buffer_mw: float
    baseline_loss: float
    policy_loss: float


def group_hours_by_local_day(
    hours: Iterable[Hour],
) -> dict[date, list[tuple[datetime, int, Hour]]]:
    """Validate observations and group them by Pacific operating date.

    Each row keeps its UTC instant, local clock hour, and source observation.
    Fall-back repeated hours remain separate rows with the same local hour.
    """
    by_day: dict[date, list[tuple[datetime, int, Hour]]] = defaultdict(list)
    seen: set[datetime] = set()
    for hour in hours:
        if not (math.isfinite(hour.forecast_mw) and math.isfinite(hour.actual_mw)):
            raise ValueError("hour demand values must be finite")
        if hour.forecast_mw <= 0 or hour.actual_mw <= 0:
            raise ValueError("hour demand values must be positive")
        if hour.start.utcoffset() is None:
            raise ValueError("hour timestamps must include a timezone")
        utc = hour.start.astimezone(timezone.utc)
        if utc in seen or utc.minute or utc.second or utc.microsecond:
            raise ValueError("hour timestamps must be unique UTC hours")
        seen.add(utc)
        local = utc.astimezone(PACIFIC)
        by_day[local.date()].append((utc, local.hour, hour))
    return dict(by_day)


def replay(
    hours: Iterable[Hour],
    policy: BufferPolicy,
    *,
    history_days: int = 56,
    minimum_samples: int = 7,
) -> list[ScoredHour]:
    """Use the same local hour from recent days, with a pooled fallback.

    Leave the prior operating day out of the fit because it overlaps the
    day-ahead decision. This is retrospective unless data vintages are known.
    """
    if history_days < 1 or minimum_samples < 1:
        raise ValueError("history_days and minimum_samples must be positive")

    by_day = group_hours_by_local_day(hours)

    results = []
    for day, records in sorted(by_day.items()):
        prior = [
            record
            for lag in range(2, history_days + 2)
            for record in by_day.get(day - timedelta(days=lag), ())
        ]
        if len(prior) < minimum_samples:
            continue
        pooled = [row.error_mw for _, _, row in prior]
        errors_by_hour = defaultdict(list)
        for _, local_hour, row in prior:
            errors_by_hour[local_hour].append(row.error_mw)
        for _, local_hour, hour in sorted(records):
            errors = errors_by_hour[local_hour]
            buffer = policy.recommend(errors if len(errors) >= minimum_samples else pooled)
            results.append(ScoredHour(
                hour=hour,
                buffer_mw=buffer,
                baseline_loss=policy.loss(hour.error_mw, 0),
                policy_loss=policy.loss(hour.error_mw, buffer),
            ))
    return results
