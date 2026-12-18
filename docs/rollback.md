# Проверка отката KazanExpress
Локальный стенд Windows, PowerShell, корень проекта, активная .venv. На время проверки приостановите трафик и публикации из Airflow и CLI. API будет кратковременно недоступен, а MLflow оставьте запущенным. Клиент на хосте и контейнер должны использовать один реестр. Скрипт по умолчанию использует порт 18000 для хоста. Внутри контейнера порт остаётся 8000.

## Проверка без изменений
```powershell
$env:API_PORT = "18000"
$env:API_URL = "http://127.0.0.1:18000"
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
Invoke-RestMethod "$env:API_URL/version"
python pipeline/rollback.py model
python pipeline/rollback.py service
```

Сохраните номер версии и Training Run ID (для первого релиза отсутствие previous ожидаемо). Предварительная проверка сервиса требует запущенный v2 и локальный v1 с другим ID.

## Репетиция отката API
```powershell
python pipeline/rollback.py service --apply
$LASTEXITCODE
docker compose ps
```

Оба образа уже должны быть собраны. Скрипт пересоздаёт только api, сверяет ID образа, версию модели и Training Run ID, запускает tests/check_api.py на v1 и возвращает v2 с повторной проверкой. Тестовые запросы могут попасть в мониторинг v2, при сбое v1 блок finally пытается восстановить v2. Успех подтверждают Service rehearsal: PASS, код 0 и healthy. Эта проверка не меняет алиасы и не доказывает откат весов. 

При прерывании или ошибке проверьте docker compose logs --tail 50 api и доступность MLflow. Для ручного возврата выполните команды ниже. Для длительного отката сервиса можно выбрать v1, учитывая отсутствие нового мониторинга в нём. Сохраните выбранные API_TAG и API_PORT в локальном .env для последующих запусков Compose, не удаляя остальные настройки. Не пересобирайте предыдущий тег из нового кода.

```powershell
$env:API_TAG = "v2"
docker compose up -d --no-build --pull never --force-recreate --wait --wait-timeout 120 api
docker compose ps
Invoke-RestMethod "$env:API_URL/version"
python tests/check_api.py
```

## Откат модели после появления второй одобренной версии
Запускайте при подтверждённой регрессии модели. Сначала проверьте python pipeline/rollback.py model. Ниже пример только для champion = 2 и previous = 1. Подставьте фактические номера. Номер Docker-образа не определяет номер версии MLflow.

```powershell
python pipeline/rollback.py model --source 2 --target 1 --apply
$LASTEXITCODE
Invoke-RestMethod "$env:API_URL/version"
```

Скрипт вызывает check_gate из publish.py для previous с действующими правилами. При BLOCKED, отсутствии previous или несовпадении версий переключение запрещено. После проверки скрипт меняет только champion, перезапускает API и проверяет версию, Training Run ID и тестовые запросы. previous остаётся на восстановленной версии. Повторное переключение на неё блокируется. Следующая штатная публикация обновит previous. Порог из review_policy.json остаётся частью образа.

Операция не атомарна. При ошибке после записи алиаса остановите трафик, сравните champion в MLflow и /version, проверьте логи. Если champion уже указывает на проверенную цель, устраните причину сбоя, выполните docker compose restart api, дождитесь healthy и повторите проверку /version и tests/check_api.py. Не возвращайте автоматически потенциально дефектную версию. Зафиксируйте время, причину, версии, ID запусков и результат проверок в отчёте.
