import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
NAME = "KazanExpressClassifier"
PORT = int(os.getenv("API_PORT", "18000"))
URL = f"http://127.0.0.1:{PORT}"

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def docker(*args, tag = None):
    env = dict(os.environ, API_PORT = str(PORT))
    if tag:
        env["API_TAG"] = tag
    return subprocess.run(["docker", *args], cwd = ROOT, env = env, check = True, stdout = subprocess.PIPE, encoding = "utf-8", timeout = 180).stdout.strip()

def image(tag):
    return docker("image", "inspect", "--format", "{{.Id}}", "kazanexpress-api:" + tag)

def running():
    cid = docker("compose", "ps", "-q", "api")
    require(cid and len(cid.splitlines()) == 1, "Expected one running API")
    info = json.loads(docker("inspect", cid))[0]
    ports = info["NetworkSettings"]["Ports"].get("8000/tcp") or []
    require(any(p["HostIp"] == "127.0.0.1" and p["HostPort"] == str(PORT)
                for p in ports), "Check API_PORT")
    return info["Image"]

def version():
    opener = build_opener(ProxyHandler({}))
    with opener.open(URL + "/version", timeout = 10) as response:
        data = json.load(response)
    require(data["model_name"] == NAME, "Unexpected classifier")
    return str(data["model_version"]), data["training_run_id"]

def smoke(expected):
    require(version() == expected, "Unexpected version or training run")
    subprocess.run([sys.executable, "tests/check_api.py"], cwd = ROOT,
                   env = dict(os.environ, API_URL = URL), check = True, timeout = 120)
    require(version() == expected, "Model changed during tests")

def deploy(tag, digest, expected):
    require(image(tag) == digest, "Image tag changed")
    print("Starting", tag, digest, flush = True)
    docker("compose", "up", "-d", "--no-build", "--pull", "never", "--force-recreate",
           "--wait", "--wait-timeout", "120", "api", tag = tag)
    require(running() == digest, "Wrong running image")
    smoke(expected)

def rehearsal(apply):
    current, old = image("v2"), image("v1")
    require(current != old and running() == current, "Expected v2 running and distinct v1")
    expected = version()
    print("v2 -> v1 -> v2, model", expected, URL, flush=True)
    if not apply:
        return
    try:
        deploy("v1", old, expected)
    finally:
        print("Restoring v2", flush = True)
        deploy("v2", current, expected)
    print("Service rehearsal: PASS")

def aliases(client):
    return {k: str(v) for k, v in client.get_registered_model(NAME).aliases.items()
            if k in ("champion", "previous")}

def rollback(client, check_gate, apply = False, source = None, target = None):
    state = aliases(client)
    print("Aliases:", state, flush = True)
    require("champion" in state, "Missing champion")
    if "previous" not in state:
        require(not apply, "No previous model. Rollback refused")
        print("No previous model. No changes.")
        return
    old, new = state["champion"], state["previous"]
    if apply:
        require((source, target) == (old, new), "Expected alias versions changed")
    require(old != new, "Already on previous version")
    model = client.get_model_version(NAME, new)
    gate = model.tags["gate_run_id"]
    approved = check_gate(client, gate)
    require(approved and approved["gate_decision"] == "PASS" and model.status == "READY",
            "Target not approved")
    require(model.run_id == approved["training_run_id"] and
            all(model.tags.get(k) == v for k, v in approved.items()), "Target metadata mismatch")
    model_id = getattr(model, "model_id", None)
    if model_id:
        require(approved["model_uri"] == f"models:/{model_id}", "Wrong artifact")
    print("Approved target:", new, model.run_id, gate, flush = True)
    if not apply:
        return
    digest = running()
    require(aliases(client) == state, "Aliases changed during validation")
    try:
        client.set_registered_model_alias(NAME, "champion", new)
        require(aliases(client)["champion"] == new, "Alias update failed")
        docker("compose", "restart", "api")
        wait_ready(digest, (new, model.run_id))
    except Exception:
        print("Check aliases and API before resuming traffic. No automatic promotion.", file = sys.stderr)
        raise
    require(aliases(client)["champion"] == new, "Concurrent publication")
    print("Model rollback: PASS")

def wait_ready(digest, expected):
    import time
    from urllib.error import URLError
    for _ in range(60):
        try:
            if version() == expected:
                break
        except (URLError, OSError):
            pass
        time.sleep(2)
    else:
        raise RuntimeError("API did not load target")
    require(running() == digest, "Service image changed")
    smoke(expected)

def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("mode", choices=["service", "model"])
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--source")
    parser.add_argument("--target")
    args = parser.parse_args()
    if args.mode == "service":
        require(not (args.source or args.target), "Service rehearsal uses v2 -> v1 -> v2")
        rehearsal(args.apply)
        return
    import mlflow
    from publish import check_gate
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    rollback(mlflow.MlflowClient(), check_gate, args.apply, args.source, args.target)

if __name__ == "__main__":
    main()
