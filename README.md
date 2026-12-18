# KazanExpress · рекомендация категории товара
При создании карточки товара на маркетплейсе продавец вводит название и получает одну из семи категорий электронных аксессуаров. Если максимальная вероятность ниже 0,70, интерфейс должен запросить дополнительную проверку. API возвращает флаг `requires_review`, решение о публикации карточки остаётся за пользователем.

**Вариант В из задания · локальная ML-модель на CPU.** На отложенной выборке 1 830 из 1 864 рекомендаций выше порога или на его границе верны. Это **98,18% при охвате 88,76%**. По всем 2 100 товарам точность 95,76%. У 236 товаров рекомендация требует проверки.

[Паспорт](project_passport.md) · [Методика](eval/README.md) · [Ошибки](reports/error_analysis.md) · [Порог](reports/threshold_analysis.md) · [Holdout](reports/holdout_summary.md) · [Эксплуатация](docs/operations.md) · [Откат](docs/rollback.md)

## Как устроен проект
`pipeline/train.py` обучает две модели на dev и сохраняет их в MLflow. Проверка качества сравнивает запуски по Run ID. Выпуск выполняется из командной строки или через Airflow. FastAPI при старте загружает версию с алиасом `champion`. После смены алиаса нужно перезапустить API. PostgreSQL хранит состояние Airflow, SQLite и локальное хранилище артефактов обслуживают MLflow.

## 1. Чистое окружение
Команды рассчитаны на Windows PowerShell, Git, Python 3.12 и Docker Desktop с WSL 2 для контейнеров. На исходном стенде Docker видел 12 логических CPU и около 7,4 ГиБ памяти. Это ориентир, минимальные требования не замерялись. Первый запуск требует доступа к пакетам и образам. Платные ключи и GPU не нужны.

Используйте новую папку и свободные порты 5000, 18000, 18080. Если уже запущен другой экземпляр проекта, сначала остановите его. У копий с одинаковым именем Compose могут совпасть имена сервисов и томов.

```powershell
git clone https://github.com/porotikovaalina02/marketplace-mlops.git
Set-Location marketplace-mlops
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -p "test_*.py" -v
python check_data.py
Get-FileHash data/processed/KazanExpress_v2.csv -Algorithm SHA256
Get-FileHash eval/v1.jsonl -Algorithm SHA256
```

Ожидаются 20 автономных тестов. Сверьте хеши с [паспортом](project_passport.md). Готовый CSV входит в Git. Для полной пересборки из [ke-products](https://huggingface.co/datasets/nyuuzyou/ke-products/tree/7a70d41fb50f86bc07ab59bc68bbcfbde652d12f) выполните `python pipeline/prepare.py`. Скрипт скачивает products.json.zst, проверяет обе контрольные суммы и заменяет CSV только при совпадении. Для стандартного запуска этот шаг можно пропустить.

## 2. MLflow и обучение
В первом терминале из корня проекта оставьте работать сервер. На чистом стенде он создаст пустой реестр. Исторические ID в паспорте относятся к исходному стенду.

```powershell
mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --allowed-hosts "127.0.0.1:5000,localhost:5000,host.docker.internal:5000"
```

Во втором терминале из корня проекта выполните следующие команды. Обучение читает Git HEAD и признак изменений. Перед обучением вывод `git status --porcelain` должен быть пустым, иначе проверка выпуска отклонит запуск.

```powershell
.\.venv\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$env:API_PORT = "18000"
$env:API_URL = "http://127.0.0.1:18000"
Invoke-RestMethod "$env:MLFLOW_TRACKING_URI/health"
git status --porcelain
python pipeline/train.py
```

Сохраните два Run ID из консоли или [MLflow](http://127.0.0.1:5000). Скрипт использует локальный порт 5000. В новых терминалах восстановите переменные окружения.

## 3. Проверка качества и выпуск
```powershell
$baseline = Read-Host "Run ID baseline_word_tfidf"
$candidate = Read-Host "Run ID candidate_char_tfidf"
python pipeline/evaluate.py --baseline $baseline --candidate $candidate
$LASTEXITCODE
```

Ожидается `PASS` и код 0. Только после этого укажите полученный Quality Gate Run ID. Повторная публикация того же кандидата должна оставить существующую версию.

```powershell
$gate = Read-Host "Quality Gate Run ID (PASS)"
python pipeline/publish.py --gate $gate
python pipeline/publish.py --gate $gate
```

При первом выпуске в пустом реестре проверьте `KazanExpressClassifier`, версию 1 и `champion`. В действующем реестре для замены модели baseline должен соответствовать текущему champion.

Для отрицательного сценария поменяйте модели местами. Ожидаются `BLOCKED`, код 1 и провал сравнения с baseline. Проверьте решение в артефакте `quality_gate.json`. При техническом сбое изучите traceback.

```powershell
python pipeline/evaluate.py --baseline $candidate --candidate $baseline
$LASTEXITCODE
```

Воспроизведение анализа на dev и оценки версии 1 выполняйте после обучения. Второй скрипт привязан к версии 1 и замороженной политике. Он обновляет отслеживаемый JSON с локальными ID. Перед повторным обучением проверьте `git diff` и используйте чистое дерево. Не подбирайте параметры по test.

```powershell
python pipeline/threshold_analysis.py
python pipeline/evaluate_holdout.py
```

## 4. Запуск API
Для запуска без Docker выполните `python -m uvicorn app.main:app --host 127.0.0.1 --port 18000` с переменной `$env:PREDICTION_LOG = "logs/predictions.jsonl"` в отдельном активированном терминале. Для Docker освободите порт и выполните команды ниже. В контейнере API слушает 8000.

```powershell
$env:API_TAG = "v2"
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
Invoke-RestMethod "$env:API_URL/health"
Invoke-RestMethod "$env:API_URL/version"
$body = @{text="USB Type-C"} | ConvertTo-Json
Invoke-RestMethod "$env:API_URL/predict" -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
python tests/check_api.py
python pipeline/monitoring_report.py --last 20
```

[Swagger UI](http://127.0.0.1:18000/docs) позволяет повторить запрос вручную. Для «USB Type-C» версия 1 предложила «Адаптеры и переходники» с вероятностью 0,481 и флагом проверки. В ответе также есть model_version и request_id. Пустая строка, число или отсутствующее поле text дают 422. Если модель недоступна, корректный запрос получает 503. Проверка реального API использует 14 названий и 6 ошибочных запросов. На исходном стенде прошли все 20.

## 5. Airflow
В новом клоне создайте локальный .env один раз. Для уже настроенного PostgreSQL сохраните действующий пароль. Не публикуйте файл и вывод Compose с раскрытыми переменными.

```powershell
if (-not (Test-Path .env)) {
    $secret = python -c "import secrets; print(secrets.token_hex(24))"
    if ($LASTEXITCODE -ne 0 -or -not $secret) { throw "Password generation failed" }
    (Get-Content .env.example) -replace '^AIRFLOW_DB_PASSWORD=.*$', "AIRFLOW_DB_PASSWORD=$secret" | Set-Content .env -Encoding Ascii
}
docker compose -f compose.airflow.yaml -f compose.release.yaml config --quiet
docker compose -f compose.airflow.yaml -f compose.release.yaml up -d --build
docker compose -f compose.airflow.yaml -f compose.release.yaml ps
```

Дождитесь healthy. Для входа admin получите пароль локально через `docker compose -f compose.airflow.yaml -f compose.release.yaml exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated`. Не включайте этот вывод в отчёт.

В [Airflow](http://localhost:18080/dags) откройте `kazanexpress_release` и выберите ручной запуск. Введите два ID обучения из шага 3.

| Сценарий | Baseline / Candidate | Publish after PASS | Ожидаемый результат |
|---|---|---|---|
| Пробный | word / char | Выкл. | validate успешен, publish пропущен |
| Блокировка | char / word | Выкл. | validate останавливает выпуск, publish не запускается |
| Повтор | word / char | Вкл. | PASS, версия 1 остаётся champion при повторе того же кандидата |

prepare проверяет данные и запуски обучения. evaluate создаёт запуск проверки. validate проверяет артефакт и связь с моделями. publish назначает алиас при разрешённой публикации. Между задачами передаются ID через XCom. DAG запускается вручную, без автоматических повторов, одновременно допускается один запуск. Обучение выполняется отдельно.

## 6. CI, диагностика и завершение
[GitHub Actions](.github/workflows/ci.yml) запускается при push, pull request и вручную через Actions → KazanExpress CI → Run workflow. Проверяются Compose, сборка API, синтаксис и автономные тесты в контейнере без сети. После тестов отдельный шаг запускает [проверку качества](pipeline/ci_gate.py) без сети и сервера MLflow. Обе модели проходят групповую кросс-валидацию на одних и тех же трёх разбиениях dev. Затем кандидат обучается на всей dev-выборке и проходит проверку на версионированных примерах. Отложенная выборка test остаётся вне обучения и расчёта метрик CI.

Локально из корня проекта после установки зависимостей выполните

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python pipeline/ci_gate.py
$LASTEXITCODE
```

Правила из [eval/rules.json](eval/rules.json) применяет та же функция `quality_gate`, что и при выпуске. В журнале отображаются метрики и результат каждой проверки. При PASS код выхода равен 0. При BLOCKED скрипт возвращает 1, и GitHub Actions отмечает запуск как неуспешный. CI не публикует модель и не меняет алиас `champion`. Для проверки работающего API с зарегистрированной моделью используйте `python tests/check_api.py`.

При 503 проверьте MLflow, алиас и `docker compose logs --tail 50 api`, затем выполните `docker compose restart api`. При ошибке привязки порта укажите свободный API_PORT и соответствующий API_URL. При несовпадении хеша проверьте файлы и окончания строк LF. При отсутствии логов проверьте права на logs для UID 10001 и отправьте POST /predict.

[Метрики и действия при сбое](docs/operations.md) · [Проверка отката](docs/rollback.md). Для сборки предыдущего образа из истории, если v1 отсутствует, используйте отдельное дерево Git. Текущий код v2 не следует маркировать тегом v1.

```powershell
git worktree add --detach ../kazan-v1 d7796d3
docker build -t kazanexpress-api:v1 ../kazan-v1
python pipeline/rollback.py service
```

Завершение работы сохраняет именованные тома PostgreSQL и Airflow. Сервер MLflow остановите через Ctrl+C.

```powershell
docker compose down
docker compose -f compose.airflow.yaml -f compose.release.yaml down
```
