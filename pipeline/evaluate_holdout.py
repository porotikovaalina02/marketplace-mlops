import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/KazanExpress_v2.csv"
POLICY = ROOT / "eval/review_policy.json"
NAME = "KazanExpressClassifier"
VERSION = "1"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def evaluate(model, policy):
    df = pd.read_csv(DATA, encoding = "utf-8-sig", dtype = {"group_id": str})
    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"]
    if (len(dev), len(test), len(df)) != (8400, 2100, 10500):
        raise ValueError("Проверь размер и разбиение KazanExpress v2")
    if df.group_id.isna().any() or test.group_id.isin(dev.group_id).any():
        raise ValueError("Некорректные группы или пересечение dev и test")
    labels = model.classes_.tolist()
    if set(test.category) != set(labels) or test.title.isna().any():
        raise ValueError("Проверь метки классов и названия товаров")

    y = test.category.to_numpy()
    probabilities = model.predict_proba(test.title)
    predictions = model.classes_[probabilities.argmax(axis = 1)]
    auto = probabilities.max(axis = 1) >= policy["confidence_threshold"]
    wrong = predictions != y
    n_auto = int(auto.sum())
    n_errors = int(wrong[auto].sum())
    if n_auto == 0:
        raise ValueError("Нет автоматических решений для расчёта точности")
    report = classification_report(y, predictions, labels = labels, output_dict = True, zero_division = 0)
    metrics = {
        "test_size": len(test),
        "test_accuracy": report["accuracy"],
        "test_macro_f1": report["macro avg"]["f1-score"],
        "test_min_recall": min(report[label]["recall"] for label in labels),
        "test_errors": int(wrong.sum()),
        "auto_count": n_auto,
        "review_count": len(test) - n_auto,
        "auto_errors": n_errors,
        "coverage": n_auto / len(test),
        "review_rate": (len(test) - n_auto) / len(test),
        "selective_accuracy": (n_auto - n_errors) / n_auto
    }
    matrix = confusion_matrix(y, predictions, labels = labels)
    return metrics, report, {"labels": labels, "rows_actual_columns_predicted": matrix.tolist()}

def main():
    import mlflow
    import mlflow.sklearn
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    version = client.get_model_version(NAME, VERSION)
    if version.tags.get("gate_decision") != "PASS" or version.run_id != version.tags["training_run_id"]:
        raise ValueError("Проверь Quality Gate и источник зарегистрированной модели")
    if sha256(DATA) != version.tags["dataset_sha256"]:
        raise ValueError("SHA-256 файла данных отличается от сохранённого в реестре")
    policy = json.loads(POLICY.read_text(encoding = "utf-8-sig"))
    threshold = policy["confidence_threshold"]
    target = policy["target_selective_accuracy"]
    if (threshold, target) != (0.70, 0.98):
        raise ValueError("Для финальной оценки версии 1 зафиксированы порог 0.70 и цель 0.98")
    model_uri = f"models:/{NAME}/{VERSION}"
    model = mlflow.sklearn.load_model(model_uri)
    metrics, report, matrix = evaluate(model, policy)
    reached = metrics["selective_accuracy"] >= target
    result = {"model_uri": model_uri, "training_run_id": version.run_id,
              "gate_run_id": version.tags["gate_run_id"], "policy": policy,
              "target_reached": reached, "metrics": metrics}
    print("Модель:", model_uri)
    for key, value in metrics.items():
        print(key, value if isinstance(value, int) else f"{value:.6f}")
    print(f"Цель {target:.0%}:", "достигнута" if reached else "не достигнута")
    out = ROOT / "reports/holdout_results.json"
    out.parent.mkdir(exist_ok = True)
    out.write_text(json.dumps(result, ensure_ascii = False, indent = 2) + "\n", encoding = "utf-8", newline = "\n")
    source = client.get_run(version.run_id)
    with mlflow.start_run(experiment_id = source.info.experiment_id, run_name = "holdout_v1") as run:
        mlflow.set_tags({"model_uri": model_uri, "training_run_id": version.run_id,
                         "gate_run_id": result["gate_run_id"], "dataset_sha256": sha256(DATA),
                         "policy_sha256": sha256(POLICY), "target_reached": str(reached)})
        mlflow.log_params(policy)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out))
        mlflow.log_artifact(str(POLICY))
        mlflow.log_dict(report, "classification_report.json")
        mlflow.log_dict(matrix, "confusion_matrix.json")
        print("Holdout Run ID:", run.info.run_id)

if __name__ == "__main__":
    main()
