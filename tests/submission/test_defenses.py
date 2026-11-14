"""Bài 2: regression checks for ten defensive controls using inert fixtures."""
import inspect
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from harness import ApiCase, csv_bytes, sample, sensor_zip


class DefenseCases(ApiCase):
    def test_D01_access_control(self):
        """Anonymous prediction is denied before model inference."""
        with patch.object(self.web.MODEL, "predict_proba") as inference:
            response = self.upload()
        self.record(http=response.status_code, inference_calls=inference.call_count)
        self.assertEqual(response.status_code, 401)
        inference.assert_not_called()

    def test_D02_csrf_required(self):
        """A logged-in request without the required CSRF header is rejected."""
        self.authenticate()
        response = self.post("/api/logout", include_csrf=False, json={})
        prediction = self.upload()
        self.record(logout_http=response.status_code, subsequent_prediction_http=prediction.status_code)
        self.assertEqual(response.status_code, 403)
        self.assertEqual(prediction.status_code, 200)

    def test_D03_generic_login_rejection(self):
        """Individual failed logins for a known and unknown account look alike."""
        self.assertEqual(self.register().status_code, 201)
        known = self.post("/api/login", json={"username": "gesture_student", "password": "incorrect-demo"})
        unknown = self.post("/api/login", json={"username": "nobody_demo", "password": "incorrect-demo"})
        self.record(http=[known.status_code, unknown.status_code], identical_body=known.json == unknown.json)
        self.assertEqual([known.status_code, unknown.status_code], [401, 401])
        self.assertEqual(known.json, unknown.json)
        self.assertEqual(set(known.json), {"error"})

    def test_D04_session_cookie_flags(self):
        """When HTTPS cookie mode is enabled, the login cookie carries the required flags."""
        self.assertEqual(self.register().status_code, 201)
        with patch.dict(self.web.app.config, {"SESSION_COOKIE_SECURE": True}):
            response = self.login()
        name = self.web.app.config["SESSION_COOKIE_NAME"]
        cookie = next(value for value in response.headers.getlist("Set-Cookie") if value.startswith(name + "="))
        flags = [part.strip() for part in cookie.split(";")[1:]]
        expected = ["HttpOnly", "SameSite=Lax", "Secure"]
        self.record(http=response.status_code, flags=[flag for flag in expected if flag in flags])
        self.assertEqual(response.status_code, 200)
        for flag in expected:
            self.assertIn(flag, flags)

    def test_D05_parameterized_queries(self):
        """The storage layer binds values separately from SQL syntax."""
        con = self.web.accounts.connection
        with patch.object(self.web.accounts, "connection", wraps=con) as connections:
            self.assertEqual(self.register().status_code, 201)
            response = self.login()
        create = inspect.getsource(self.web.AccountStore.create)
        find = inspect.getsource(self.web.AccountStore.find)
        self.record(login_http=response.status_code, storage_connections=connections.call_count,
                    create_binds_tuple="(username, password_hash)" in create,
                    find_binds_tuple="(username,)" in find)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(connections.call_count, 2)
        self.assertIn("VALUES ({marker}, {marker})', (username, password_hash)", create)
        self.assertIn("WHERE username = {marker}', (username,)", find)

    def test_D06_render_prediction_as_text(self):
        """The real API works and selected UI fields use text insertion."""
        self.authenticate()
        prediction = self.upload()
        script = self.client.get("/static/app.js")
        self.addCleanup(script.close)
        fields = ("$('prediction').textContent", "name.textContent", "$('fileLabel').textContent")
        self.record(prediction_http=prediction.status_code, js_http=script.status_code,
                    text_sinks_present=all(field in script.text for field in fields))
        self.assertEqual(prediction.status_code, 200)
        self.assertEqual(script.status_code, 200)
        for field in fields:
            self.assertIn(field, script.text)
        self.assertNotIn(".innerHTML", script.text)

    def test_D07_upload_type_allowlist(self):
        """Ordinary prose with an unsupported extension is rejected before inference."""
        self.authenticate()
        with patch.object(self.web.MODEL, "predict_proba") as inference:
            response = self.upload(b"Ghi chu mau.", "notes.md")
        self.record(http=response.status_code, inference_calls=inference.call_count)
        self.assertEqual(response.status_code, 400)
        inference.assert_not_called()

    def test_D08_upload_size_limit(self):
        """Check the 5 MiB default and exercise enforcement with a smaller test limit."""
        self.authenticate()
        default = self.web.app.config["MAX_CONTENT_LENGTH"]
        self.assertEqual(default, 5 * 1024 * 1024)
        with patch.dict(self.web.app.config, {"MAX_CONTENT_LENGTH": 1024}):
            with patch.object(self.web.MODEL, "predict_proba") as inference:
                response = self.upload(csv_bytes(sample()))
        self.record(http=response.status_code, default_limit=default, test_limit=1024,
                    inference_calls=inference.call_count)
        self.assertEqual(response.status_code, 413)
        inference.assert_not_called()

    def test_D09_archive_in_memory(self):
        """A normal Sensor Logger ZIP is processed without extraction to a file path."""
        self.authenticate()
        with patch.object(ZipFile, "extract") as extract, patch.object(ZipFile, "extractall") as extractall:
            response = self.upload(sensor_zip(sample()), "sample.zip")
        self.record(http=response.status_code, rows=response.json.get("rows"),
                    extraction_calls=extract.call_count + extractall.call_count)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["rows"], 178)
        extract.assert_not_called()
        extractall.assert_not_called()

    def test_D10_sensor_offset_robustness(self):
        """The classifier is consistent for a benign fixed calibration offset."""
        self.authenticate()
        values = sample()
        clean = self.upload(csv_bytes(values))
        offset = self.upload(csv_bytes(values + np.array([0.25, -0.125, 0.5, 0.02, -0.01, 0.03])))
        self.assertEqual((clean.status_code, offset.status_code), (200, 200))
        first = {item["key"]: item["probability"] for item in clean.json["probabilities"]}
        second = {item["key"]: item["probability"] for item in offset.json["probabilities"]}
        max_delta = round(max(abs(first[key] - second[key]) for key in first), 2)
        self.record(http=[200, 200], gestures=[clean.json["gesture_key"], offset.json["gesture_key"]],
                    max_delta_pp=max_delta)
        self.assertEqual(clean.json["gesture_key"], offset.json["gesture_key"])
        self.assertLessEqual(max_delta, 0.05)
