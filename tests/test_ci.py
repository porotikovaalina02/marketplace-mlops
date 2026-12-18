import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID
import httpx
from app.main import app
from pipeline.evaluate import load_eval, quality_gate

ROOT = Path(__file__).resolve().parents[1]
RULES, CASES = load_eval()
POLICY = json.loads((ROOT / "eval/review_policy.json").read_text(encoding="utf-8-sig"))
THRESHOLD = POLICY["confidence_threshold"]

class GateTests(unittest.TestCase):
    def passes(self, f1 = 0.95, recall = 0.91, baseline = 0.94, correct = 14, invalid = 6):
        metrics = {"dev_macro_f1": f1, "dev_min_recall": recall}
        checks = quality_gate(metrics, baseline, correct, invalid, RULES)
        self.assertEqual(len(checks), 5)
        return all(checks.values())

    def test_eval_v1(self):
        self.assertEqual(RULES["version"], "v1")
        self.assertEqual(len(CASES), 20)
        self.assertEqual(len(RULES["labels"]), 7)
        self.assertEqual(THRESHOLD, 0.70)

    def test_inclusive_limits(self):
        self.assertTrue(self.passes(f1 = 0.90, baseline = 0.90, recall = 0.80, correct = 11))

    def test_reject_each_violation(self):
        for change in (dict(f1 = 0.899, baseline = 0.89), dict(recall = 0.799),
                       dict(correct = 10), dict(invalid = 5), dict(baseline = 0.951)):
            with self.subTest(change = change):
                self.assertFalse(self.passes(**change))

    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            self.passes(f1 = float("nan"))


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = SimpleNamespace(
            name = "KazanExpressClassifier", version = "7", run_id = "a" * 32,
            threshold = THRESHOLD, predict = Mock(return_value = ("Кабели", 0.95))
        )
        self.enterContext(patch("app.main.load_classifier", return_value = self.model))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport = httpx.ASGITransport(app = app), base_url = "http://test"
        ))

    async def test_health_and_version(self):
        health = await self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        response = await self.client.get("/version")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["training_run_id"], self.model.run_id)
        self.assertEqual(data["model_version"], self.model.version)
        self.assertEqual(data["confidence_threshold"], THRESHOLD)

    async def test_eval_http_contract(self):
        request_ids = set()
        for case in CASES:
            with self.subTest(case = case["id"]):
                self.model.predict.reset_mock()
                response = await self.client.post("/predict", json = case["input"])
                self.assertEqual(response.status_code, case["status"])
                if case["category"] == "invalid":
                    self.model.predict.assert_not_called()
                    continue
                self.model.predict.assert_called_once_with(case["input"]["text"].strip())
                body = response.json()
                self.assertEqual(body["category"], "Кабели")
                self.assertEqual(body["model_version"], "7")
                request_ids.add(UUID(body["request_id"]))
        self.assertEqual(len(request_ids), 14)

    async def test_manual_review_boundary(self):
        for score, review in [(0.6999, True), (0.7, False), (0.7001, False)]:
            with self.subTest(score = score):
                self.model.predict.return_value = ("Кабели", score)
                response = await self.client.post("/predict", json = {"text": "USB"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["confidence"], score)
                self.assertIs(response.json()["requires_review"], review)

    async def test_length_limit(self):
        for length, status in [(200, 200), (201, 422)]:
            response = await self.client.post("/predict", json={"text": "я" * length})
            self.assertEqual(response.status_code, status)
        self.model.predict.assert_called_once()

    async def test_model_unavailable(self):
        app.state.classifier = None
        for path in ("/health", "/version"):
            response = await self.client.get(path)
            self.assertEqual(response.status_code, 503)
        response = await self.client.post("/predict", json = {"text": "USB"})
        self.assertEqual(response.status_code, 503)
        self.model.predict.assert_not_called()
