"""Fit capacity-constrained daily buffers from prior forecast errors."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
import math
from typing import Any

from decision import BufferPolicy
from replay import PACIFIC, Hour, ScoredHour, group_hours_by_local_day


@dataclass(frozen=True)
class ProfileDiagnostics:
    target_date: date
    solver_name: str
    solver_version: str
    solver_status: str
    training_cutoff_date: date
    training_start_date: date
    training_end_date: date
    sample_counts: tuple[int, ...]
    pooled_fallback: tuple[bool, ...]
    training_objective: float
    capacity_used_mwh: float
    max_buffer_mw: float
    ramp_limit_mw: float
    daily_capacity_mwh: float
    maximum_ramp_rate_mw_per_hour: float
    cap_binding_slots: int


@dataclass(frozen=True)
class ConstrainedReplay:
    scored_hours: tuple[ScoredHour, ...]
    diagnostics: tuple[ProfileDiagnostics, ...]


def replay_constrained(
    hours: Iterable[Hour],
    policy: BufferPolicy,
    *,
    history_days: int = 56,
    minimum_samples: int = 7,
    max_buffer_mw: float,
    ramp_limit_mw: float,
    daily_capacity_mwh: float,
) -> ConstrainedReplay:
    """Fit one daily buffer profile with a deterministic linear program.

    For each target interval, the objective is the mean asymmetric loss over
    prior errors from the same Pacific clock hour. It uses pooled history when
    that hour has fewer than ``minimum_samples`` observations. Each target
    interval has a nonnegative buffer, a per-interval upper bound, an adjacent
    UTC-hour ramp bound, and the target day's total MW-hour capacity budget.

    The prior operating day is omitted, like :func:`replay`. Target-day actuals
    are used only to score the fitted profile after the solve.
    """
    _validate_settings(
        history_days,
        minimum_samples,
        max_buffer_mw,
        ramp_limit_mw,
        daily_capacity_mwh,
    )
    solver = _new_solver()
    by_day = group_hours_by_local_day(hours)
    scored: list[ScoredHour] = []
    diagnostics: list[ProfileDiagnostics] = []

    for target_date, records in sorted(by_day.items()):
        prior = [
            record
            for lag in range(2, history_days + 2)
            for record in by_day.get(target_date - timedelta(days=lag), ())
        ]
        if len(prior) < minimum_samples:
            continue

        pooled_errors = [row.error_mw for _, _, row in prior]
        errors_by_hour: dict[int, list[float]] = {hour: [] for hour in range(24)}
        for _, local_hour, row in prior:
            errors_by_hour[local_hour].append(row.error_mw)

        slot_errors: list[list[float]] = []
        fallback: list[bool] = []
        for _, local_hour, _ in sorted(records):
            errors = errors_by_hour[local_hour]
            use_pooled = len(errors) < minimum_samples
            slot_errors.append(pooled_errors if use_pooled else errors)
            fallback.append(use_pooled)

        ordered_records = sorted(records)
        transition_hours = [
            (right[0] - left[0]).total_seconds() / 3600
            for left, right in zip(ordered_records, ordered_records[1:])
        ]
        profile, objective_value, solver_version = _solve_profile(
            solver,
            slot_errors,
            transition_hours,
            policy,
            max_buffer_mw=max_buffer_mw,
            ramp_limit_mw=ramp_limit_mw,
            daily_capacity_mwh=daily_capacity_mwh,
        )
        day_scored = [
            ScoredHour(
                hour=row,
                buffer_mw=buffer,
                baseline_loss=policy.loss(row.error_mw, 0),
                policy_loss=policy.loss(row.error_mw, buffer),
            )
            for (_, _, row), buffer in zip(ordered_records, profile, strict=True)
        ]
        scored.extend(day_scored)
        ramp_rates = [
            abs(right - left) / elapsed_hours
            for left, right, elapsed_hours in zip(
                profile[:-1], profile[1:], transition_hours, strict=True
            )
        ]
        diagnostics.append(ProfileDiagnostics(
            target_date=target_date,
            solver_name="OR-Tools GLOP",
            solver_version=solver_version,
            solver_status="OPTIMAL",
            training_cutoff_date=target_date - timedelta(days=2),
            training_start_date=min(utc.astimezone(PACIFIC).date() for utc, _, _ in prior),
            training_end_date=max(utc.astimezone(PACIFIC).date() for utc, _, _ in prior),
            sample_counts=tuple(len(errors) for errors in slot_errors),
            pooled_fallback=tuple(fallback),
            training_objective=objective_value,
            capacity_used_mwh=sum(profile),
            max_buffer_mw=max_buffer_mw,
            ramp_limit_mw=ramp_limit_mw,
            daily_capacity_mwh=daily_capacity_mwh,
            maximum_ramp_rate_mw_per_hour=max(ramp_rates, default=0.0),
            cap_binding_slots=sum(
                math.isclose(value, max_buffer_mw, rel_tol=1e-8, abs_tol=1e-7)
                for value in profile
            ),
        ))

    return ConstrainedReplay(tuple(scored), tuple(diagnostics))


def _validate_settings(
    history_days: int,
    minimum_samples: int,
    max_buffer_mw: float,
    ramp_limit_mw: float,
    daily_capacity_mwh: float,
) -> None:
    if type(history_days) is not int or history_days < 1:
        raise ValueError("history_days must be a positive integer")
    if type(minimum_samples) is not int or minimum_samples < 1:
        raise ValueError("minimum_samples must be a positive integer")
    for name, value in (
        ("max_buffer_mw", max_buffer_mw),
        ("ramp_limit_mw", ramp_limit_mw),
        ("daily_capacity_mwh", daily_capacity_mwh),
    ):
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")


def _new_solver() -> Any:
    try:
        from ortools.linear_solver import pywraplp
    except ImportError as exc:
        raise ImportError(
            "constrained replay requires the optional OR-Tools package; "
            "install with `python -m pip install -e '.[optimization]'`"
        ) from exc
    solver = pywraplp.Solver.CreateSolver("GLOP")
    if solver is None:
        raise RuntimeError("OR-Tools could not create the GLOP linear solver")
    return solver


def _solve_profile(
    solver: Any,
    slot_errors: list[list[float]],
    transition_hours: list[float],
    policy: BufferPolicy,
    *,
    max_buffer_mw: float,
    ramp_limit_mw: float,
    daily_capacity_mwh: float,
) -> tuple[list[float], float, str]:
    solver.Clear()
    infinity = solver.infinity()
    buffers = [
        solver.NumVar(0.0, max_buffer_mw, f"buffer_{index}")
        for index in range(len(slot_errors))
    ]
    objective = solver.Objective()
    for index, errors in enumerate(slot_errors):
        if not errors:
            raise ValueError(f"target slot {index} has no training errors")
        weight = 1.0 / len(errors)
        for scenario, error in enumerate(errors):
            shortage = solver.NumVar(0.0, infinity, f"shortage_{index}_{scenario}")
            surplus = solver.NumVar(0.0, infinity, f"surplus_{index}_{scenario}")
            solver.Add(shortage >= error - buffers[index])
            solver.Add(surplus >= buffers[index] - error)
            objective.SetCoefficient(shortage, policy.shortage_cost * weight)
            objective.SetCoefficient(surplus, policy.surplus_cost * weight)
    if len(transition_hours) != max(0, len(buffers) - 1):
        raise ValueError("transition_hours must describe each adjacent slot pair")
    for index, elapsed_hours in enumerate(transition_hours, start=1):
        if not math.isfinite(elapsed_hours) or elapsed_hours <= 0:
            raise ValueError("adjacent slots must have positive elapsed time")
        allowed_change = ramp_limit_mw * elapsed_hours
        solver.Add(buffers[index] - buffers[index - 1] <= allowed_change)
        solver.Add(buffers[index - 1] - buffers[index] <= allowed_change)
    solver.Add(solver.Sum(buffers) <= daily_capacity_mwh)
    objective.SetMinimization()

    status = solver.Solve()
    if status != solver.OPTIMAL:
        raise RuntimeError(f"OR-Tools GLOP solve failed with status {status}")
    return (
        [max(0.0, variable.solution_value()) for variable in buffers],
        float(objective.Value()),
        str(solver.SolverVersion()),
    )
