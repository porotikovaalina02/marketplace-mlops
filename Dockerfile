FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /service
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
RUN useradd --create-home --uid 10001 api
COPY app/*.py ./app/
COPY eval/rules.json eval/review_policy.json ./eval/
USER api
RUN python -c "from app.main import app"
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=40s --retries=4 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
