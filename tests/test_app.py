"""Small AppTest checks for navigation and the prediction form."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class BookSightSmokeTests(unittest.TestCase):
    def test_app_starts_and_shows_six_links(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.get("page_link")), 6)

    def test_default_booking_returns_a_score(self):
        app = AppTest.from_file(str(ROOT / "app_pages" / "predict.py"), default_timeout=120).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        score_card = next(block.value for block in app.markdown if "MODEL SCORE" in block.value)
        self.assertIn("Raw model score, not a calibrated probability.", score_card)
        explanation = next(block.value for block in app.markdown if "Why this result?" in block.value)
        self.assertEqual(explanation.count("driver-row"), 5)

    def test_invalid_lead_time_shows_an_error(self):
        app = AppTest.from_file(str(ROOT / "app_pages" / "predict.py"), default_timeout=60).run()
        app.number_input(key="booking_lead_time").set_value(801)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Lead time must be between 0 and 800 days." in item.value for item in app.error))

    def test_dashboard_combines_identical_booking_profiles(self):
        app = AppTest.from_file(str(ROOT / "app_pages" / "dashboard.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0)
        table = next(block.value for block in app.markdown if "watch-table" in block.value)
        self.assertEqual(table.count("<tr>") - 1, 5)
        self.assertIn("<th>Record #</th>", table)
        self.assertIn("records share these details", table)


if __name__ == "__main__":
    unittest.main()
