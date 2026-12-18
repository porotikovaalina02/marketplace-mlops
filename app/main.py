import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from .model import Classifier, load_classifier
from .monitoring import monitor, open_log
from .schemas import Prediction, Product

logger = logging.getLogger("uvicorn.error")

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = None
    try:
        classifier = load_classifier()
        app.state.classifier = classifier
        logger.info("Загружена %s, версия %s", classifier.name, classifier.version)
    except Exception:
        logger.exception("Ошибка загрузки модели. Проверь MLflow и перезапусти API.")
    app.state.prediction_log = open_log()
    try:
        yield
    finally:
        if app.state.prediction_log is not None:
            app.state.prediction_log.close()
        app.state.classifier = None

app = FastAPI(
    title = "KazanExpress Classification API",
    description = "Сервис классификации товаров маркетплейса",
    version = "1.0.0",
    lifespan = lifespan
)
app.middleware("http")(monitor)

def get_classifier(request: Request) -> Classifier:
    classifier = request.app.state.classifier
    if classifier is None:
        raise HTTPException(status_code=503, detail="Модель недоступна")
    return classifier

@app.get("/health")
def health(request: Request):
    get_classifier(request)
    return {"status": "ok"}

@app.get("/version")
def version(request: Request):
    classifier = get_classifier(request)
    return {
        "model_name": classifier.name,
        "model_version": classifier.version,
        "training_run_id": classifier.run_id,
        "confidence_threshold": classifier.threshold
    }

@app.post("/predict", response_model=Prediction)
def predict(product: Product, request: Request):
    classifier = get_classifier(request)
    category, confidence = classifier.predict(product.text)
    prediction = Prediction(
        category = category,
        confidence = confidence,
        requires_review = confidence < classifier.threshold,
        model_version = classifier.version,
        request_id = request.state.request_id
    )
    request.state.prediction = prediction
    return prediction
