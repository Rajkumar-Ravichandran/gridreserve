from datetime import datetime, timedelta, timezone
import math
import unittest

from decision import BufferPolicy
from replay import Hour, replay


class ReplayTests(unittest.TestCase):
    def test_prior_day_and_future_never_change_a_decision(self):
        start = datetime(2026, 1, 1, 20, tzinfo=timezone.utc)
        hours = [Hour(start + timedelta(days=i), 100, 102 + i) for i in range(10)]
        policy = BufferPolicy(1, 1)
        before = replay(hours, policy, minimum_samples=2)
        perturbed = [*hours[:8], Hour(hours[8].start, 100, 9000), hours[9]]
        after = replay(reversed(perturbed), policy, minimum_samples=2)
        self.assertEqual(before[-1], after[-1])
        self.assertEqual(before[-1].buffer_mw, 5)
        self.assertLess(before[-1].policy_loss, before[-1].baseline_loss)

    def test_rejects_duplicate_instants(self):
        start = datetime(2026, 1, 1, 20, tzinfo=timezone.utc)
        same = start.astimezone(timezone(timedelta(hours=-8)))
        with self.assertRaisesRegex(ValueError, "unique UTC hours"):
            replay([Hour(start, 100, 110), Hour(same, 100, 110)], BufferPolicy(1, 1))

    def test_warmup_hours_do_not_get_scored(self):
        start = datetime(2026, 1, 1, 20, tzinfo=timezone.utc)
        self.assertEqual(replay([Hour(start, 100, 110)], BufferPolicy(1, 1)), [])

    def test_invalid_hour_values_fail_before_warmup(self):
        start = datetime(2026, 1, 1, 20, tzinfo=timezone.utc)
        for value in (0, -1, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite|positive"):
                replay([Hour(start, 100, value)], BufferPolicy(1, 1))
