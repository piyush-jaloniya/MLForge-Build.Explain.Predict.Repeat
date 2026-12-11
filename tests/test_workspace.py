import unittest
from uuid import uuid4
from threading import Event
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import auth
from backend.db.database import create_tables
from backend.jobs import JobQueue
from backend.main import app
from config import Settings
from ml_engine.models.registry import ModelRecord, registry


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        create_tables()

    def test_production_token_and_origin(self):
        settings = Settings(env="production", access_tokens={"reviewer": "test-token-value" * 3},
                            secret_key="test-secret-used-only-in-tests" * 3)
        with patch.object(auth, "get_settings", return_value=settings):
            client = TestClient(app, base_url="https://testserver")
            self.assertEqual(client.get("/api/data/samples").status_code, 401)
            self.assertEqual(client.post("/api/auth/login", json={"token": "bad"}).status_code, 401)
            login = client.post("/api/auth/login", json={"token": "test-token-value" * 3})
            self.assertEqual(login.status_code, 200)
            self.assertIn("HttpOnly", login.headers["set-cookie"])
            self.assertIn("Secure", login.headers["set-cookie"])
            self.assertEqual(client.get("/api/data/samples").status_code, 200)
            self.assertEqual(client.post("/api/data/load-sample", params={"name": "iris"},
                                         headers={"Origin": "https://untrusted.example"}).status_code, 403)
            self.assertEqual(client.post("/api/auth/logout").status_code, 200)
            self.assertEqual(client.get("/api/data/samples").status_code, 401)

    def test_cancelled_training_cannot_publish_results(self):
        run_id = str(uuid4())
        registry.register(ModelRecord(run_id, "test-session", "ridge", "classical", "regression", ["x"], "y"))
        self.assertTrue(registry.update(run_id, status="running"))
        self.assertTrue(registry.update(run_id, status="cancelled"))
        self.assertFalse(registry.update(run_id, status="complete", artifact_path="obsolete.pkl"))
        self.assertEqual(registry.get(run_id).status, "cancelled")
        self.assertIsNone(registry.get(run_id).artifact_path)

    def test_restart_marks_unfinished_runs_interrupted(self):
        run_id = str(uuid4())
        registry.register(ModelRecord(run_id, "test-session", "ridge", "classical", "regression", ["x"], "y"))
        registry.recover_interrupted()
        record = registry.get(run_id)
        self.assertEqual(record.status, "failed")
        self.assertIn("server restarted", record.error_message)

    def test_request_limit_recovers_at_next_window(self):
        bucket = ("api", str(uuid4()))
        with patch.object(auth.time, "monotonic", return_value=120):
            self.assertTrue(auth._allow_request(bucket, 1))
            self.assertFalse(auth._allow_request(bucket, 1))
        with patch.object(auth.time, "monotonic", return_value=180):
            self.assertTrue(auth._allow_request(bucket, 1))

    def test_queue_bounds_and_context(self):
        queue = JobQueue(1, 0)
        free = Event()
        identity = auth.owner_context.set("testing-owner")
        try:
            task = queue.submit(lambda: (free.wait(5), auth.owner_context.get())[1])
            with self.assertRaises(HTTPException) as full:
                queue.submit(lambda: None)
            self.assertEqual(full.exception.status_code, 429)
        finally:
            auth.owner_context.reset(identity)
            free.set()
        self.assertEqual(task.result(timeout=5), "testing-owner")
