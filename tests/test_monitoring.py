import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from app.main import app
from pipeline.monitoring_report import read_events, summarize

class MonitoringTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "predictions.jsonl"
        self.enterContext(patch.dict(os.environ, PREDICTION_LOG=str(self.path)))
        self.model = SimpleNamespace(name = "demo", version = "1", run_id = "a" * 32, threshold = 0.7, predict = Mock(return_value = ("Кабели", 0.49)))
        self.enterContext(patch("app.main.load_classifier", return_value = self.model))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        transport = httpx.ASGITransport(app = app, raise_app_exceptions = False)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport = transport, base_url = "http://test"))

    async def test_no_raw_input_or_health_checks(self):
        await self.client.get("/health")
        await self.client.get("/version")
        result = await self.client.post("/predict", json = {"text": "PRIVATE_TITLE"})
        invalid = await self.client.post("/predict", json = {"text": ["PRIVATE_TITLE"]})
        self.assertEqual(invalid.status_code, 422)
        rows, skipped = read_events(self.path)
        self.assertEqual((len(rows), skipped), (2, 0))
        self.assertNotIn("PRIVATE_TITLE", self.path.read_text(encoding = "utf-8"))
        self.assertEqual(rows[0]["request_id"], result.json()["request_id"])
        self.assertEqual(rows[1]["request_id"], invalid.headers["X-Request-ID"])
        self.assertIsNone(rows[1]["category"])
        report = summarize(rows)
        self.assertEqual(report["review_pct"], 100)
        self.assertEqual(report["client_error_pct"], 50)
        self.assertEqual(report["server_error_pct"], 0)

    async def test_service_errors(self):
        self.model.predict.side_effect = RuntimeError("PRIVATE_EXCEPTION")
        error = await self.client.post("/predict", json = {"text": "USB"})
        app.state.classifier = None
        missing = await self.client.post("/predict", json = {"text": "USB"})
        self.assertEqual((error.status_code, missing.status_code), (500, 503))
        rows, _ = read_events(self.path)
        self.assertNotIn("PRIVATE_EXCEPTION", self.path.read_text(encoding = "utf-8"))
        self.assertEqual([r["status_code"] for r in rows], [500, 503])
        self.assertIsNone(summarize(rows)["review_pct"])

    async def test_parallel_ids_and_p95(self):
        results = await asyncio.gather(*[self.client.post("/predict", json = {"text": "USB"}) for _ in range(20)])
        rows, skipped = read_events(self.path)
        self.assertEqual((len(rows), skipped), (20, 0))
        ids = {r.json()["request_id"] for r in results}
        self.assertEqual(len(ids), 20)
        self.assertEqual(ids, {r["request_id"] for r in rows})
        for i, row in enumerate(rows, 1):
            row["latency_ms"] = i
        self.assertEqual(summarize(rows)["p95_latency_ms"], 19)

    async def test_rotation(self):
        app.state.prediction_log.maxBytes = 380
        for _ in range(3):
            await self.client.post("/predict", json = {"text": "USB"})
        self.assertTrue(Path(str(self.path) + ".1").exists())
        with self.path.open("a", encoding = "utf-8") as log:
            log.write("broken\n")
        rows, skipped = read_events(self.path)
        self.assertEqual((len(rows), skipped), (3, 1))
