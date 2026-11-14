"""Exercise actual Flask routes with an isolated SQLite database."""
import io
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
CLASSES = {"up", "down", "left", "right", "circle"}


def sample(rows=178):
    time = np.linspace(0, 2 * np.pi, rows)
    return np.column_stack([np.sin(time * (i + 1)) for i in range(len(CHANNELS))])


def csv_bytes(values, channels=CHANNELS):
    data = io.StringIO()
    np.savetxt(data, values, delimiter=",", fmt="%.17g",
               header=",".join(channels), comments="")
    return data.getvalue().encode("utf-8")


def sensor_zip(values):
    ts = np.arange(len(values)) / 100
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name, axes in (("Accelerometer.csv", values[:, :3]),
                           ("Gyroscope.csv", values[:, 3:])):
            table = csv_bytes(np.column_stack((ts, axes)), ("seconds_elapsed", "x", "y", "z"))
            archive.writestr(name, table)
    return data.getvalue()


class ApiCase(unittest.TestCase):
    def setUp(self):
        self.evidence = {}
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.db = directory / "accounts.sqlite"
        self.enterContext(patch.dict(os.environ, {"DATABASE_URL": ""}))
        # Import once with an isolated startup database, then use one fresh store per case.
        with patch.dict(os.environ, {"DATABASE_PATH": str(directory / "startup.sqlite")}):
            import app as web
        self.web = web
        store = web.AccountStore(url="", path=self.db)
        store.initialize()
        self.enterContext(patch.object(web, "accounts", store))
        self.enterContext(patch.dict(web.app.config, {"TESTING": True, "SESSION_COOKIE_SECURE": False}))
        self.client = self.new_client()

    def new_client(self):
        client = self.web.app.test_client()
        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        # Read the token from the rendered HTML, just as the browser does.
        import re
        token = re.search(r'<meta name="csrf-token" content="([^"]+)">', page.text)
        self.assertIsNotNone(token)
        self.token = token.group(1)
        return client

    def post(self, url, *, include_csrf=True, **kwargs):
        response = self.client.post(
            url, headers={"X-CSRF-Token": self.token} if include_csrf else {}, **kwargs
        )
        if response.is_json and response.json.get("csrf"):
            self.token = response.json["csrf"]
        return response

    def register(self):
        return self.post("/api/register", json={"username": "gesture_student", "password": "local-demo-123"})

    def login(self):
        return self.post("/api/login", json={"username": "gesture_student", "password": "local-demo-123"})

    def authenticate(self):
        self.assertEqual(self.register().status_code, 201)
        self.assertEqual(self.login().status_code, 200)

    def upload(self, data=None, name="sample.csv"):
        content = csv_bytes(sample()) if data is None else data
        return self.post("/api/predict", data={"file": (io.BytesIO(content), name)})

    def quiet_expected_error(self):
        return self.assertLogs(self.web.app.logger, logging.ERROR)

    def record(self, **evidence):
        self.evidence.update(evidence)
