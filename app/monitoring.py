import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from fastapi import Request

logger = logging.getLogger("uvicorn.error")

def open_log():
    path = os.getenv("PREDICTION_LOG")
    if not path:
        return None
    target = Path(path)
    target.parent.mkdir(parents = True, exist_ok = True)
    return RotatingFileHandler(target, maxBytes = 5 * 1024 * 1024, backupCount = 3, encoding = "utf-8")

async def monitor(request: Request, call_next):
    if request.method != "POST" or request.url.path != "/predict":
        return await call_next(request)

    start = perf_counter()
    request.state.request_id = uuid4()
    model = getattr(request.app.state, "classifier", None)
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": str(request.state.request_id),
        "model_version": getattr(model, "version", None),
        "status_code": 500,
        "category": None,
        "confidence": None,
        "requires_review": None
    }
    try:
        response = await call_next(request)
        event["status_code"] = response.status_code
        response.headers["X-Request-ID"] = event["request_id"]
        if response.status_code == 200:
            prediction = request.state.prediction
            event.update(category = prediction.category, confidence = prediction.confidence, requires_review = prediction.requires_review)
        return response
    finally:
        event["latency_ms"] = round((perf_counter() - start) * 1000, 3)
        handler = getattr(request.app.state, "prediction_log", None)
        if handler is not None:
            try:
                line = json.dumps(event, ensure_ascii = False, allow_nan = False)
                record = logging.LogRecord("predict", logging.INFO, __file__, 0, line, (), None)
                await asyncio.to_thread(handler.handle, record)
            except Exception:
                logger.error("Не удалось записать метрики запроса %s", event["request_id"])
