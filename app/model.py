import json
import os
from dataclasses import dataclass
from pathlib import Path
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"

@dataclass
class Classifier:
    pipeline: Pipeline
    name: str
    version: str
    run_id: str
    threshold: float
    def predict(self, text: str):
        probabilities = self.pipeline.predict_proba([text])[0]
        index = int(probabilities.argmax())
        return str(self.pipeline.classes_[index]), float(probabilities[index])

def load_classifier() -> Classifier:
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    name = "KazanExpressClassifier"
    version = mlflow.MlflowClient().get_model_version_by_alias(name, "champion")
    if version.status != "READY" or version.tags.get("gate_decision") != "PASS":
        raise RuntimeError("Для champion ожидаются READY и gate_decision=PASS")
    pipeline = mlflow.sklearn.load_model(f"models:/{name}/{version.version}")
    policy = json.loads((EVAL_DIR / "review_policy.json").read_text(encoding="utf-8-sig"))
    threshold = float(policy["confidence_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Порог уверенности должен быть от 0 до 1")
    classifier = Classifier(pipeline, name, str(version.version), version.run_id, threshold)
    classifier.predict("Кабель USB-C")
    return classifier
