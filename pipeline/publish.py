import argparse
import os
import sys
import mlflow
from mlflow import MlflowClient
from evaluate import load_eval, quality_gate

NAME = "KazanExpressClassifier"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def check_gate(client, gate_id):
    gate = client.get_run(gate_id)
    tags = gate.data.tags
    require(gate.info.status == "FINISHED" and gate.info.lifecycle_stage == "active"
            and tags.get("stage") == "quality_gate", "Нужен завершённый запуск quality_gate")
    report = mlflow.artifacts.load_dict(f"runs:/{gate_id}/quality_gate.json")
    require(tags["gate_decision"] == report["decision"], "Решение и тег расходятся")
    if report["decision"] == "BLOCKED":
        print("BLOCKED — публикация отменена:", ", ".join(report["failed_checks"]))
        return None
    require(report["decision"] == "PASS" and report["failed_checks"] == [], "Проверка не пройдена")
    rules, _ = load_eval()
    saved = mlflow.artifacts.load_dict(f"runs:/{gate_id}/eval/rules.json")
    require(rules == saved and tags["eval_sha256"] == rules["sha256"], "Правила или примеры изменились. Повтори evaluate.py")
    models = report["models"]
    for role in ("baseline", "candidate"):
        item = models[role]
        require(item["run_id"] == tags[role + "_run_id"], "Не совпадает Run ID")
        run = client.get_run(item["run_id"])
        source = run.data.tags
        require(run.info.status == "FINISHED" and run.info.lifecycle_stage == "active" and run.info.experiment_id == gate.info.experiment_id and source["git_dirty"] == "False", "Проверь запуск обучения")
        for key in ("dataset_sha256", "eval_sha256", "eval_version"):
            require(source[key] == tags[key], f"Не совпадает {key}")
        for key in ("git_commit", "model_uri"):
            require(source[key] == item[key], f"Не совпадает {key}")
        for key in ("dev_macro_f1", "dev_min_recall"):
            require(run.data.metrics[key] == item["metrics"][key], f"Изменилась метрика {key}")
        for key in ("eval_correct", "invalid_rejected"):
            require(gate.data.metrics[role + "_" + key] == item["metrics"][key],
                    f"Не совпадает {key}")
    candidate = models["candidate"]
    base = models["baseline"]
    require(base["run_id"] != candidate["run_id"], "Запуски совпадают")
    metrics = candidate["metrics"]
    checks = quality_gate(metrics, base["metrics"]["dev_macro_f1"], metrics["eval_correct"], metrics["invalid_rejected"], rules)
    require(checks == report["checks"] and all(checks.values()), "Повторная проверка не пройдена")
    model_id = candidate["model_uri"].removeprefix("models:/")
    require(client.get_logged_model(model_id).source_run_id == candidate["run_id"], "Модель не связана с нужным запуском обучения")
    return {
        "gate_run_id": gate_id, "gate_decision": "PASS",
        "training_run_id": candidate["run_id"], "baseline_run_id": base["run_id"],
        "model_uri": candidate["model_uri"], "git_commit": candidate["git_commit"],
        "dataset_sha256": tags["dataset_sha256"], "eval_version": tags["eval_version"],
        "eval_sha256": tags["eval_sha256"]
    }

def publish(client, tags):
    registered = client.search_registered_models(f"name = '{NAME}'")
    champion = None
    existing = None
    if registered:
        if "champion" in registered[0].aliases:
            champion = client.get_model_version_by_alias(NAME, "champion")
        token = None
        while True:
            page = client.search_model_versions(f"name = '{NAME}'", page_token = token)
            for version in page:
                if version.tags.get("model_uri") == tags["model_uri"]:
                    existing = version
            token = page.token
            if not token:
                break
    if champion:
        if existing and str(champion.version) == str(existing.version):
            print(f"Версия {existing.version} уже назначена champion. Изменений нет.")
            return
        require(champion.run_id == tags["baseline_run_id"],
                "Baseline не совпадает с champion. Повтори проверку с актуальной моделью")
    if existing:
        version = existing
    else:
        version = mlflow.register_model(tags["model_uri"], NAME, tags=tags)
    require(version.status == "READY" and version.run_id == tags["training_run_id"], "Проверь статус и источник зарегистрированной версии")
    if champion:
        client.set_registered_model_alias(NAME, "previous", champion.version)
    client.set_registered_model_alias(NAME, "champion", version.version)
    current = client.get_model_version_by_alias(NAME, "champion")
    require(str(current.version) == str(version.version), "Не удалось подтвердить alias")
    print(f"{NAME} — версия {current.version}")
    print(f"Модель: models:/{NAME}@champion")
    print("Training Run ID:", current.run_id)
    print("Quality Gate Run ID:", tags["gate_run_id"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", required = True, help = "Run ID проверки Quality Gate")
    args = parser.parse_args()
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    tags = check_gate(client, args.gate)
    if tags is None:
        return 1
    publish(client, tags)
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("Ошибка публикации:", exc, file = sys.stderr)
        sys.exit(2)
