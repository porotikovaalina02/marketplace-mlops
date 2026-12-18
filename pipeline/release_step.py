import hashlib
import json
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def check(condition, message):
    if not condition:
        raise ValueError(message)

def run(stage, *ids):
    import mlflow
    from evaluate import load_eval
    from publish import check_gate, publish
    check(all(re.fullmatch("[0-9a-f]{32}", v) for v in ids), "Invalid MLflow ID")
    baseline, candidate = ids[-2:]
    check(baseline != candidate, "Expected distinct runs")
    pair = dict(baseline = baseline, candidate = candidate)
    client = mlflow.MlflowClient()
    if stage == "prepare":
        rules, cases = load_eval()
        path = ROOT / "data/processed/KazanExpress_v2.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        experiment = client.get_experiment_by_name("KazanExpress Classification")
        check(experiment is not None, "Experiment not found")
        for run_id in pair.values():
            source = client.get_run(run_id)
            tags = source.data.tags
            check(source.info.experiment_id == experiment.experiment_id
                  and source.info.status == "FINISHED" and source.info.lifecycle_stage == "active"
                  and tags["git_dirty"] == "False", "Training run not eligible")
            check(tags["dataset_sha256"] == digest and tags["eval_sha256"] == rules["sha256"]
                  and tags["eval_version"] == rules["version"], "Dataset or eval mismatch")
            model_id = tags["model_uri"].removeprefix("models:/")
            check(client.get_logged_model(model_id).source_run_id == run_id, "Wrong model source")
        print("Verified dataset", digest, "and", len(cases), "eval cases")
        return pair

    if stage == "evaluate":
        proc = subprocess.run([sys.executable, str(ROOT / "pipeline/evaluate.py"),
                               "--baseline", baseline, "--candidate", candidate],
                              stdout = subprocess.PIPE, text = True)
        print(proc.stdout)
        matches = re.findall(r"^Quality Gate Run ID:\s*([0-9a-f]{32})\s*$", proc.stdout, re.M)
        check(len(matches) == 1 and proc.returncode in (0, 1), "Evaluation failed")
        gate_id = matches[0]
        gate = client.get_run(gate_id)
        expected = "PASS" if proc.returncode == 0 else "BLOCKED"
        check(gate.info.status == "FINISHED" and gate.data.tags.get("gate_decision") == expected,
              "Gate status does not match evaluator exit code")
        for role, run_id in pair.items():
            check(gate.data.tags[role + "_run_id"] == run_id, "Gate pair mismatch")
        return dict(pair, gate = gate_id, decision = expected)

    check(stage in ("validate", "publish") and len(ids) == 3, "Invalid step")
    gate_id = ids[0]
    tags = check_gate(client, gate_id)
    check(tags is not None, "BLOCKED: publication prohibited")
    check(tags["gate_decision"] == "PASS" and tags["training_run_id"] == candidate
          and tags["baseline_run_id"] == baseline, "Gate pair mismatch")
    if stage == "publish":
        publish(client, tags)
    return dict(pair, gate = gate_id, decision = "PASS")

if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = run(*sys.argv[1:])
    print(json.dumps(result))
