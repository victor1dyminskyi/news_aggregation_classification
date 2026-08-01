# newsclf

News aggregation + classification MLOps pipeline, built per
`MLops News Classification (1).pdf`. Ingestion pulls articles from RSS feeds into a
shared Postgres `article` table, preprocessing cleans them, training fits TF-IDF and
compares 3 candidate models, tracked in MLflow.

## One-time setup

```
brew install uv
uv sync
cp .env.example .env     # if .env doesn't already exist
```

## Running it

First time only, in this order (the `app`/`airflow` containers need a trained model
to exist before they're useful):

```
docker compose up -d postgres         # start just Postgres first (localhost:5433)
uv run python -m newsclf.db           # create the article table (safe to re-run)
uv run python -m newsclf.ingestion    # fetch RSS (+ telegram, if configured) into Postgres
uv run python -m newsclf.preprocessing
uv run python -m newsclf.training     # trains + registers news-classifier in MLflow
docker compose up -d                  # now bring up app + airflow too
```

After that, day to day, `docker compose up -d` alone is enough.

Check what landed in the DB:

```
docker compose exec postgres psql -U newsuser -d newsdb -c "select count(*) from article;"
```

Running ingestion again only inserts genuinely new articles — duplicates are skipped
via the `url` unique constraint on the `article` table.

## Adding sources

Edit `config/sources.yaml` — no code changes needed. Add an RSS feed under
`rss_feeds`, or a Telegram channel username under `telegram_channels`.

## Telegram setup (not done yet)

1. Go to https://my.telegram.org, log in with your phone number, open "API
   development tools", create an app. You'll get an `api_id` and `api_hash`.
2. Put them in `.env` as `TELEGRAM_API_ID` and `TELEGRAM_API_HASH`.
3. Add channel usernames (no `@`, no `https://t.me/` prefix) to
   `telegram_channels` in `config/sources.yaml`.
4. Run `uv run python -m newsclf.ingestion` — the first run will ask you to log in
   interactively (phone number + code sent to Telegram) and saves a `.session` file
   so you won't be asked again.

## Preprocessing (step 2)

```
uv run python -m newsclf.preprocessing
```

Cleans every `raw` article (lowercase, strip HTML tags/URLs/emoji/punctuation),
saves the result into `cleaned_content`, and flips `status` to `processed` (or
`failed` if nothing usable is left after cleaning). Safe to re-run — it only ever
looks at rows still marked `raw`.

Stopword removal, tokenization and TF-IDF vectorization aren't separate scripts —
they happen together in one `scikit-learn` call (`TfidfVectorizer`) when we get to
training, since that's genuinely how the library does it.

## Training (step 3)

```
uv run python -m newsclf.training
```

Downloads the BBC News dataset (2225 articles, 5 categories) and the AG News test
split (7,600 articles, 4 categories) on first run, caches both under `data/`. Fits
one `TfidfVectorizer` on the BBC training split, trains Logistic Regression (one
model per category), Naive Bayes, and a linear SVM on it, evaluates all 3 on the
BBC test split (20%) and on the AG News rows whose category overlaps with BBC's
(business/sport/tech only — `politics`/`entertainment`/`World` have no counterpart
across the two datasets). Every run — params, metrics, confusion matrix image, the
model, and the fitted vectorizer — gets logged to MLflow, and the best model (by
weighted F1 on the BBC test split) gets registered as a new version of
`news-classifier`. It's only promoted to the `"champion"` alias (the one the API
actually serves) if it beats the current champion's BBC weighted-F1 — the very
first training run always becomes champion, since there's nothing to beat yet.

View results:

```
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

then open http://localhost:5001 — the 3 runs live under the `news-classification`
experiment, the registered model under the "Models" tab.

## Deployment (step 4): Prediction API + Airflow, daily at 08:00

`docker compose up -d` brings up 3 containers: `postgres`, `app` (our FastAPI
Prediction API), and `airflow` (real Airflow, official image, `standalone` mode —
one process running both scheduler and webserver, SQLite metadata DB, no
Celery/Redis needed for a single-machine setup like this).

**Prediction API** (`http://localhost:8000`):
- `POST /classify` — `{"text": "..."}` → `{"label": "sport"}` (or whichever category).
  Cleans the text and runs it through the current champion model.
- `GET /articles?category=business&date=2026-08-01` — both filters optional, reads
  straight from Postgres.
- `POST /internal/run-ingestion` / `run-preprocessing` / `run-classification` — what
  the Airflow DAG calls; not meant for a human, no auth since it's internal-only on
  the docker network.
- Reloads the champion model automatically on every container start/restart — no
  manual step, satisfies the spec's availability requirement.

**Airflow** (`http://localhost:8080`, user `admin`): the standalone command
generates a random admin password on first start, saved in the container at
`/opt/airflow/standalone_admin_password.txt` —
`docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt` to
read it. The `daily_pipeline` DAG (in `dags/daily_pipeline.py`) runs
`run_ingestion → run_preprocessing → run_classification` in order, scheduled for
08:00 every day. New DAGs start **paused** — unpause once from the UI (or
`docker compose exec airflow airflow dags unpause daily_pipeline`) or it'll never
fire. Trigger a run manually to test:
`docker compose exec airflow airflow dags trigger daily_pipeline`.

## What's next

- Weekly retraining DAG — same pattern as `daily_pipeline.py`, pointed at a new
  `/internal/run-training` endpoint, on a `0 3 * * 0` (Sunday 3am) schedule. The
  "don't demote a worse model" guard in `training.py` already makes this safe to
  run unattended.
- Evidently AI drift monitoring, to trigger retraining automatically instead of
  only on a fixed schedule.
- S3 for model/dataset backups (currently local `data/`/`mlartifacts/` folders).
- Finish Telegram ingestion once real `api_id`/`api_hash` credentials are added.
