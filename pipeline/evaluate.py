import argparse
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_eval():
    rules = json.loads((ROOT / "eval/rules.json").read_text(encoding = "utf-8-sig"))
    raw = (ROOT / "eval" / (rules["version"] + ".jsonl")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != rules["sha256"]:
        raise ValueError("SHA-256 набора eval не совпадает с rules.json")
    cases = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Повторяются ID примеров")
    for category in ("normal", "boundary"):
        labels = [c["expected"] for c in cases if c["category"] == category]
        if sorted(labels) != sorted(rules["labels"]):
            raise ValueError(f"Неполный набор категорий в {category}")
    for case in cases:
        invalid = case["category"] == "invalid"
        if case["category"] not in ("normal", "boundary", "invalid"):
            raise ValueError(case["id"])
        if case["status"] != (422 if invalid else 200) or (invalid and case["expected"] is not None):
            raise ValueError(f"Проверь ожидаемый ответ для {case['id']}")
    if sum(c["category"] == "invalid" for c in cases) != rules["invalid_required"]:
        raise ValueError("Число некорректных примеров не совпадает с правилами")
    return rules, cases

def validate_text(payload, max_chars):
    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str):
        return None
    text = text.strip()
    return text if 1 <= len(text) <= max_chars else None

def evaluate_cases(model, cases, rules):
    correct = rejected = 0
    for case in cases:
        text = validate_text(case["input"], rules["max_chars"])
        if text is None:
            status, prediction = 422, None
        else:
            status, prediction = 200, model.predict([text])[0]
        ok = status == case["status"] and prediction == case["expected"]
        if case["category"] == "invalid":
            rejected += int(ok)
        else:
            correct += int(ok)
        if not ok:
            print(f"{case['id']}: ожидалось {case['status']} {case['expected']}, "
                  f"получено {status} {prediction}")
    print(f"Верных категорий: {correct}/{len(cases) - rules['invalid_required']}")
    print(f"Отклонено некорректных запросов: {rejected}/{rules['invalid_required']}")
    return correct, rejected

def quality_gate(metrics, baseline_f1, correct, rejected, rules):
    f1 = metrics["dev_macro_f1"]
    recall = metrics["dev_min_recall"]
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (f1, recall, baseline_f1)):
        raise ValueError("Некорректное значение метрики")
    return {
        "Macro F1": f1 >= rules["dev_macro_f1_min"],
        "Минимальный Recall": recall >= rules["dev_min_recall"],
        "Примеры normal и boundary": correct >= rules["eval_min_correct"],
        "Проверка входных данных": rejected == rules["invalid_required"],
        "Сравнение с Baseline": rules["allow_metric_degradation"] or f1 >= baseline_f1
    }

def main():
    import mlflow
    import mlflow.sklearn
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required = True, help = "Run ID базовой модели")
    parser.add_argument("--candidate", required = True, help = "Run ID проверяемой модели")
    args = parser.parse_args()
    if args.baseline == args.candidate:
        parser.error("Нужны два разных запуска")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    rules, cases = load_eval()
    baseline = mlflow.get_run(args.baseline)
    candidate = mlflow.get_run(args.candidate)
    for run in (baseline, candidate):
        tags = run.data.tags
        if run.info.status != "FINISHED" or tags.get("git_dirty") != "False":
            raise ValueError(f"Проверь статус и git_dirty запуска {run.info.run_id}")
        if tags["eval_sha256"] != rules["sha256"] or tags["eval_version"] != rules["version"]:
            raise ValueError("Набор eval отличается от записанного в MLflow")
    if baseline.data.tags["dataset_sha256"] != candidate.data.tags["dataset_sha256"]:
        raise ValueError("Модели обучены на разных версиях данных")
    if baseline.info.experiment_id != candidate.info.experiment_id:
        raise ValueError("Запуски принадлежат разным экспериментам")
    with mlflow.start_run(
        experiment_id = candidate.info.experiment_id,
        run_name = "quality_gate",
        tags = {
            "stage": "quality_gate",
            "baseline_run_id": args.baseline,
            "candidate_run_id": args.candidate,
            "dataset_sha256": candidate.data.tags["dataset_sha256"],
            "eval_version": rules["version"],
            "eval_sha256": rules["sha256"],
            "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        },
    ) as gate_run:
        print("Quality Gate Run ID:", gate_run.info.run_id)
        mlflow.log_dict(rules, "eval/rules.json")
        mlflow.log_artifact(str(ROOT / "eval" / (rules["version"] + ".jsonl")), artifact_path="eval")
        mlflow.log_params({key: value for key, value in rules.items() if key not in {"labels", "version", "sha256"}})
        results = {}
        for role, run in (("baseline", baseline), ("candidate", candidate)):
            print(f"{role} — {run.info.run_id}")
            uri = run.data.tags["model_uri"]
            model = mlflow.sklearn.load_model(uri)
            correct, rejected = evaluate_cases(model, cases, rules)
            metrics = {
                "dev_macro_f1": run.data.metrics["dev_macro_f1"],
                "dev_min_recall": run.data.metrics["dev_min_recall"],
                "eval_correct": correct,
                "invalid_rejected": rejected
            }
            print(f"Macro F1: {metrics['dev_macro_f1']:.6f}")
            print(f"Минимальный Recall: {metrics['dev_min_recall']:.6f}")
            mlflow.log_metrics({f"{role}_{key}": value for key, value in metrics.items()})
            results[role] = {
                "run_id": run.info.run_id,
                "model_uri": uri,
                "git_commit": run.data.tags["git_commit"],
                "metrics": metrics
            }
        baseline_f1 = results["baseline"]["metrics"]["dev_macro_f1"]
        current = results["candidate"]["metrics"]
        delta = current["dev_macro_f1"] - baseline_f1
        checks = quality_gate(current, baseline_f1, current["eval_correct"], current["invalid_rejected"], rules)
        failed = [name for name, passed in checks.items() if not passed]
        decision = "BLOCKED" if failed else "PASS"
        for name, passed in checks.items():
            print(name, "PASS" if passed else "FAIL")
        mlflow.log_metric("delta_macro_f1", delta)
        mlflow.log_dict({
            "decision": decision,
            "checks": checks,
            "failed_checks": failed,
            "delta_macro_f1": delta,
            "models": results,
            "validation_scope": "offline",
        }, "quality_gate.json")
        mlflow.set_tags({"gate_decision": decision, "failed_checks": ", ".join(failed)})
        print(f"Разница Macro F1: {delta:+.6f}")
        print("Quality Gate:", decision)
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
