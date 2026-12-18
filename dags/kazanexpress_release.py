import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from airflow.sdk import DAG, Param, get_current_context, task
from airflow.sdk.exceptions import AirflowSkipException

PYTHON = "/home/airflow/mlenv/bin/python"
ROOT = "/opt/project"

logger = logging.getLogger("airflow.task")

def run_step(stage, *args):
    env = {
        k: v for k, v in os.environ.items()
        if k in ("HOME", "PATH", "LANG", "MLFLOW_TRACKING_URI", "MLFLOW_HTTP_REQUEST_TIMEOUT", "MLFLOW_HTTP_REQUEST_MAX_RETRIES")}
    env.update(PYTHONDONTWRITEBYTECODE = "1", PYTHONUTF8 = "1")
    logger.info("Запуск этапа %s", stage)
    proc = subprocess.run([PYTHON, "pipeline/release_step.py", stage, *args], cwd = ROOT, env = env, text = True, capture_output = True, timeout = 600)
    if proc.stderr:
        for line in proc.stderr.splitlines():
            if proc.returncode == 0:
                logger.info("%s", line)
            else:
                logger.error("%s", line)
    proc.check_returncode()
    result = json.loads(proc.stdout)
    logger.info("Этап %s успешно завершён", stage)
    return result

with DAG(
    dag_id = "kazanexpress_release",
    schedule = None,
    start_date = datetime(2026, 1, 1, tzinfo = timezone.utc),
    catchup = False,
    max_active_runs = 1,
    default_args = {"retries": 0},
    params = {
        "baseline": Param(type = "string", pattern = "^[0-9a-f]{32}$", title = "Baseline Run ID"),
        "candidate": Param(type = "string", pattern = "^[0-9a-f]{32}$", title = "Candidate Run ID"),
        "allow_publish": Param(False, type = "boolean", title = "Publish after PASS")},
    tags = ["kazanexpress", "mlflow"]
) as dag:

    @task
    def prepare():
        params = get_current_context()["params"]
        return run_step("prepare", params["baseline"], params["candidate"])

    @task
    def evaluate(pair):
        return run_step("evaluate", pair["baseline"], pair["candidate"])

    @task
    def validate(result):
        return run_step("validate", result["gate"], result["baseline"], result["candidate"])

    @task
    def publish(verified):
        if get_current_context()["params"]["allow_publish"] is not True:
            raise AirflowSkipException("Dry run: publication disabled")
        return run_step("publish", verified["gate"], verified["baseline"], verified["candidate"])
    publish(validate(evaluate(prepare())))