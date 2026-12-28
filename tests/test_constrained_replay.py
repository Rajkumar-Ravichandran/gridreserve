from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import unittest

from constrained_replay import replay_constrained
from decision import BufferPolicy
from replay import Hour


PACIFIC = ZoneInfo("America/Los_Angeles")


def _hour(day: int, local_hour: int, error: float, *, month: int = 1) -> Hour:
    start = datetime(2026, month, day, local_hour, tzinfo=PACIFIC)
    return Hour(start, 100.0, 100.0 + error)


def _history_and_target() -> list[Hour]:
    rows = []
    for day in (1, 2):
        rows.extend((_hour(day, 0, 10), _hour(day, 1, 20)))
    # The day before the target is omitted from fitting.
    rows.extend((_hour(3, 0, 90), _hour(3, 1, -90)))
    rows.extend((_hour(4, 0, 12), _hour(4, 1, 18)))
    return rows


@unittest.skipUnless(
    __import__("importlib").util.find_spec("ortools") is not None,
    "install the optional optimization extra to run OR-Tools tests",
)
class ConstrainedReplayTests(unittest.TestCase):
    def _target_rows(self, rows, target_day: int = 4):
        result = replay_constrained(
            rows,
            BufferPolicy(9, 1),
            history_days=5,
            minimum_samples=2,
            max_buffer_mw=20,
            ramp_limit_mw=5,
            daily_capacity_mwh=25,
        )
        target = [
            row for row in result.scored_hours
            if row.hour.start.astimezone(PACIFIC).day == target_day
        ]
        diagnostic = next(
            item for item in result.diagnostics if item.target_date.day == target_day
        )
        return target, diagnostic

    def test_capacity_and_ramp_constraints_shape_profile(self):
        target, diagnostic = self._target_rows(_history_and_target())
        self.assertEqual([row.buffer_mw for row in target], [10, 15])
        self.assertLessEqual(sum(row.buffer_mw for row in target), 25 + 1e-7)
        self.assertLessEqual(abs(target[1].buffer_mw - target[0].buffer_mw), 5 + 1e-7)
        self.assertEqual(diagnostic.solver_status, "OPTIMAL")
        self.assertEqual(diagnostic.solver_name, "OR-Tools GLOP")
        self.assertEqual(diagnostic.training_start_date.isoformat(), "2026-01-01")
        self.assertEqual(diagnostic.training_end_date.isoformat(), "2026-01-02")
        self.assertEqual(diagnostic.sample_counts, (2, 2))
        self.assertEqual(diagnostic.pooled_fallback, (False, False))
        self.assertAlmostEqual(diagnostic.capacity_used_mwh, 25)
        self.assertAlmostEqual(diagnostic.maximum_ramp_rate_mw_per_hour, 5)
        feasible_costs = []
        policy = BufferPolicy(9, 1)
        for first in range(21):
            for second in range(21):
                if abs(second - first) <= 5 and first + second <= 25:
                    empirical_cost = (
                        sum(policy.loss(error, first) for error in (10, 10)) / 2
                        + sum(policy.loss(error, second) for error in (20, 20)) / 2
                    )
                    feasible_costs.append(empirical_cost)
        self.assertAlmostEqual(diagnostic.training_objective, min(feasible_costs))

    def test_ramp_limit_scales_with_missing_elapsed_hours(self):
        rows = []
        for day in (1, 2):
            rows.extend((_hour(day, 0, 0), _hour(day, 2, 20)))
        rows.extend((_hour(3, 0, 80), _hour(3, 2, -80)))
        rows.extend((_hour(4, 0, 0), _hour(4, 2, 20)))
        result = replay_constrained(
            rows,
            BufferPolicy(9, 1),
            history_days=5,
            minimum_samples=2,
            max_buffer_mw=30,
            ramp_limit_mw=2,
            daily_capacity_mwh=50,
        )
        target = [row for row in result.scored_hours if row.hour.start.astimezone(PACIFIC).day == 4]
        diagnostic = next(item for item in result.diagnostics if item.target_date.day == 4)
        self.assertLessEqual(abs(target[1].buffer_mw - target[0].buffer_mw), 4 + 1e-7)
        self.assertLessEqual(diagnostic.maximum_ramp_rate_mw_per_hour, 2 + 1e-7)

    def test_target_and_future_actuals_do_not_change_fitted_profile(self):
        rows = _history_and_target()
        changed = [
            Hour(row.start, row.forecast_mw, 1_000_000 if row.start.astimezone(PACIFIC).day >= 4 else row.actual_mw)
            for row in rows
        ]
        target_before, _ = self._target_rows(rows)
        target_after, _ = self._target_rows(changed)
        self.assertEqual(
            [row.buffer_mw for row in target_before],
            [row.buffer_mw for row in target_after],
        )

    def test_sparse_local_hour_uses_pooled_training_fallback(self):
        rows = _history_and_target()
        # Add a target hour absent from the same-hour training sample.
        rows.append(_hour(4, 2, 15))
        result = replay_constrained(
            rows,
            BufferPolicy(1, 1),
            history_days=5,
            minimum_samples=2,
            max_buffer_mw=30,
            ramp_limit_mw=30,
            daily_capacity_mwh=90,
        )
        diagnostic = next(item for item in result.diagnostics if item.target_date.day == 4)
        self.assertEqual(diagnostic.sample_counts[-1], 4)
        self.assertTrue(diagnostic.pooled_fallback[-1])

    def test_negative_history_and_zero_budget_produce_zero_buffer(self):
        rows = []
        for day in (1, 2):
            rows.extend((_hour(day, 0, -5), _hour(day, 1, -8)))
        rows.extend((_hour(3, 0, 100), _hour(3, 1, 100)))
        rows.extend((_hour(4, 0, 20), _hour(4, 1, 30)))
        result = replay_constrained(
            rows,
            BufferPolicy(9, 1),
            history_days=5,
            minimum_samples=2,
            max_buffer_mw=50,
            ramp_limit_mw=50,
            daily_capacity_mwh=0,
        )
        target = [row for row in result.scored_hours if row.hour.start.astimezone(PACIFIC).day == 4]
        self.assertEqual([row.buffer_mw for row in target], [0, 0])

    def test_repeated_fall_hour_keeps_both_utc_slots_and_ramp(self):
        rows = []
        for day in (28, 29):
            rows.extend((_hour(day, 0, 10, month=10), _hour(day, 1, 20, month=10)))
        rows.extend((_hour(30, 0, 30, month=10), _hour(30, 1, -30, month=10)))
        start = datetime(2026, 11, 1, 0, tzinfo=PACIFIC).astimezone(timezone.utc)
        for index in range(25):
            utc = start + timedelta(hours=index)
            local = utc.astimezone(PACIFIC)
            rows.append(Hour(local, 100, 100 + (10 if local.hour == 0 else 20)))
        result = replay_constrained(
            rows,
            BufferPolicy(9, 1),
            history_days=5,
            minimum_samples=2,
            max_buffer_mw=30,
            ramp_limit_mw=5,
            daily_capacity_mwh=500,
        )
        target = [row for row in result.scored_hours if row.hour.start.astimezone(PACIFIC).date().isoformat() == "2026-11-01"]
        repeated = [row for row in target if row.hour.start.astimezone(PACIFIC).hour == 1]
        self.assertEqual(len(target), 25)
        self.assertEqual(len(repeated), 2)
        ordered = [row.buffer_mw for row in target]
        self.assertTrue(all(abs(b - a) <= 5 + 1e-7 for a, b in zip(ordered, ordered[1:])))

    def test_invalid_settings_are_rejected(self):
        for name, value in (("max_buffer_mw", -1), ("ramp_limit_mw", float("nan")), ("daily_capacity_mwh", -1)):
            options = {"max_buffer_mw": 20, "ramp_limit_mw": 5, "daily_capacity_mwh": 25}
            options[name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                replay_constrained(
                    _history_and_target(),
                    BufferPolicy(9, 1),
                    history_days=5,
                    minimum_samples=2,
                    **options,
                )


if __name__ == "__main__":
    unittest.main()
