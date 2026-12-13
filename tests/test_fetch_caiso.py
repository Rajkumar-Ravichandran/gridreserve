"""Public API query boundaries must preserve Pacific operating days."""

import unittest
from datetime import date
from urllib.parse import parse_qs, urlparse

from fetch_caiso import query_url


class QueryUrlTests(unittest.TestCase):
    def test_spring_transition_is_a_23_hour_day(self):
        query = parse_qs(urlparse(query_url(date(2025, 3, 9), date(2025, 3, 10), "DAM")).query)
        self.assertEqual(query["startdatetime"], ["20250309T08:00-0000"])
        self.assertEqual(query["enddatetime"], ["20250310T07:00-0000"])
        self.assertEqual(query["market_run_id"], ["DAM"])

    def test_fall_transition_is_a_25_hour_day(self):
        query = parse_qs(urlparse(query_url(date(2025, 11, 2), date(2025, 11, 3), "ACTUAL")).query)
        self.assertEqual(query["startdatetime"], ["20251102T07:00-0000"])
        self.assertEqual(query["enddatetime"], ["20251103T08:00-0000"])

    def test_rejects_oversized_or_empty_range(self):
        for end in (date(2025, 7, 1), date(2025, 8, 1)):
            with self.subTest(end=end), self.assertRaises(ValueError):
                query_url(date(2025, 7, 1), end, "DAM")


if __name__ == "__main__":
    unittest.main()
