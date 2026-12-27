import unittest
from streamlit.testing.v1 import AppTest

class AppTests(unittest.TestCase):
    def test_default_forecast(self):
        app = AppTest.from_file("app.py", default_timeout=60).run()
        self.assertFalse(list(app.exception))
        self.assertTrue(any("Forecast performance" in heading.value for heading in app.subheader))
