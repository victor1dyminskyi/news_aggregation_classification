from datetime import datetime

import requests
from airflow import DAG
from airflow.operators.python import PythonOperator

APP_BASE_URL = "http://app:8000"


def call(endpoint):
    response = requests.post(f"{APP_BASE_URL}{endpoint}", timeout=300)
    response.raise_for_status()
    print(response.json())


with DAG(
    dag_id="daily_pipeline",
    description="ingest RSS/Telegram -> clean -> classify, once a day",
    start_date=datetime(2026, 1, 1),
    schedule="0 8 * * *",
    catchup=False,
) as dag:
    run_ingestion = PythonOperator(
        task_id="run_ingestion",
        python_callable=lambda: call("/internal/run-ingestion"),
    )
    run_preprocessing = PythonOperator(
        task_id="run_preprocessing",
        python_callable=lambda: call("/internal/run-preprocessing"),
    )
    run_classification = PythonOperator(
        task_id="run_classification",
        python_callable=lambda: call("/internal/run-classification"),
    )

    run_ingestion >> run_preprocessing >> run_classification
