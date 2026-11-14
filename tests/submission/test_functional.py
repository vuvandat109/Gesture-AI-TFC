"""Bài 1: ten functional API/system checks."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psycopg
from werkzeug.security import check_password_hash

from harness import ApiCase, CLASSES, csv_bytes, sample, sensor_zip


class FunctionalCases(ApiCase):
    def test_F01_health(self):
        """Automation: application, SQLite and TF-C readiness."""
        response = self.client.get("/api/health")
        self.record(http=response.status_code, **response.json)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")
        self.assertEqual(response.json["account_storage"], "sqlite")
        self.assertIs(response.json["model_ready"], True)
        self.assertIn("TF-C", response.json["model"])

    def test_F02_register_and_persist(self):
        """Automation: API registration, account persistence and password hashing."""
        response = self.register()
        reopened = self.web.AccountStore(url="", path=Path(self.db))
        account = reopened.find("gesture_student")
        self.record(http=response.status_code, next_step=response.json["next"], persisted=account is not None)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json["next"], "login")
        self.assertIsNotNone(account)
        self.assertNotEqual(account["password_hash"], "local-demo-123")
        self.assertTrue(check_password_hash(account["password_hash"], "local-demo-123"))
        self.assertNotIn("password_hash", response.json)

    def test_F03_session_lifecycle(self):
        """Automation: signup, login, real prediction, logout and session clearing."""
        registration = self.register()
        login = self.login()
        prediction = self.upload()
        logout = self.post("/api/logout", json={})
        after = self.upload()
        codes = [r.status_code for r in (registration, login, prediction, logout, after)]
        self.record(http_sequence=codes)
        self.assertEqual(codes, [201, 200, 200, 200, 401])

    def test_F04_row_boundaries(self):
        """Automation: the parser enforces minimum and maximum row count."""
        self.authenticate()
        codes = {n: self.upload(csv_bytes(sample(n))).status_code for n in (19, 20, 10000, 10001)}
        self.record(rows_to_http=codes)
        self.assertEqual(codes, {19: 400, 20: 200, 10000: 200, 10001: 400})

    def test_F05_real_probabilities(self):
        """AI: contract for five real TF-C probabilities and highest score."""
        self.authenticate()
        response = self.upload()
        self.assertEqual(response.status_code, 200)
        body = response.json
        items = body["probabilities"]
        scores = [item["probability"] for item in items]
        self.record(http=response.status_code, rows=body["rows"], gesture=body["gesture_key"],
                    confidence=body["confidence"], scores=scores, score_sum=round(sum(scores), 2))
        self.assertEqual(len(scores), 5)
        self.assertEqual({item["key"] for item in items}, CLASSES)
        self.assertTrue(all(np.isfinite(v) and 0 <= v <= 100 for v in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertAlmostEqual(sum(scores), 100, delta=0.03)
        self.assertEqual(body["gesture_key"], items[0]["key"])
        self.assertEqual(body["prediction"], items[0]["label"])
        self.assertEqual(body["confidence"], scores[0])
        self.assertEqual(body["rows"], 178)
        self.assertIs(body["gyro_used_by_model"], True)

    def test_F06_csv_zip_equivalence(self):
        """AI: equivalent timestamp-aligned sensor data produce equivalent predictions."""
        self.authenticate()
        values = sample()
        csv_response = self.upload(csv_bytes(values))
        zip_response = self.upload(sensor_zip(values), "sensor.zip")
        self.assertEqual((csv_response.status_code, zip_response.status_code), (200, 200))
        a, b = csv_response.json, zip_response.json
        self.record(http=[200, 200], csv_gesture=a["gesture_key"], zip_gesture=b["gesture_key"],
                    csv_confidence=a["confidence"], zip_confidence=b["confidence"], zip_rows=b["rows"])
        self.assertEqual(a["rows"], b["rows"])
        self.assertEqual(a["gesture_key"], b["gesture_key"])
        first = {item["key"]: item["probability"] for item in a["probabilities"]}
        second = {item["key"]: item["probability"] for item in b["probabilities"]}
        self.assertEqual(first.keys(), second.keys())
        for key in first:
            self.assertAlmostEqual(first[key], second[key], delta=0.02)

    def test_F07_repeatability(self):
        """AI: three identical valid requests have stable predictions."""
        self.authenticate()
        responses = [self.upload() for _ in range(3)]
        self.assertEqual([r.status_code for r in responses], [200, 200, 200])
        signatures = [(r.json["gesture_key"], r.json["probabilities"]) for r in responses]
        self.record(http=[200, 200, 200], gestures=[r.json["gesture_key"] for r in responses],
                    confidences=[r.json["confidence"] for r in responses])
        self.assertEqual(signatures[0], signatures[1])
        self.assertEqual(signatures[0], signatures[2])

    def test_F08_model_unavailable(self):
        """Mock: absent model changes health and returns service unavailable."""
        self.authenticate()
        with patch.object(self.web, "MODEL", None):
            health = self.client.get("/api/health")
            response = self.upload()
        self.record(health_http=health.status_code, model_ready=health.json["model_ready"],
                    prediction_http=response.status_code)
        self.assertEqual(health.status_code, 200)
        self.assertIs(health.json["model_ready"], False)
        self.assertEqual(response.status_code, 503)
        self.assertIn("error", response.json)

    def test_F09_database_unavailable(self):
        """Mock: login handles a storage exception and suppresses internal details."""
        with patch.object(self.web.accounts, "find", side_effect=psycopg.OperationalError("TEST_DB_MARKER")) as find:
            with self.quiet_expected_error():
                response = self.login()
        self.record(http=response.status_code, storage_calls=find.call_count, detail_hidden="TEST_DB_MARKER" not in response.text)
        find.assert_called_once_with("gesture_student")
        self.assertEqual(response.status_code, 503)
        self.assertIn("error", response.json)
        self.assertNotIn("TEST_DB_MARKER", response.text)

    def test_F10_controlled_scores(self):
        """Mock: known model output verifies the real API response mapping."""
        self.authenticate()
        wanted = {"up": .05, "down": .10, "left": .20, "right": .55, "circle": .10}
        controlled = [[wanted[k] for k in self.web.MODEL.classes_]]
        with patch.object(self.web.MODEL, "predict_proba", return_value=controlled) as mock:
            response = self.upload()
        self.assertEqual(response.status_code, 200)
        mock.assert_called_once()
        shape = mock.call_args.args[0].shape
        self.record(http=response.status_code, model_input_shape=shape,
                    gesture=response.json["gesture_key"], confidence=response.json["confidence"])
        self.assertEqual(shape, (1, 1068))
        self.assertEqual(response.json["gesture_key"], "right")
        self.assertEqual(response.json["confidence"], 55.0)
        self.assertEqual({p["key"]: p["probability"] for p in response.json["probabilities"]},
                         {k: round(v * 100, 2) for k, v in wanted.items()})
