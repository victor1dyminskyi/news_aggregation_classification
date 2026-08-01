import logging

import joblib
import mlflow
import mlflow.artifacts
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from newsclf import config, db, preprocessing

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("prediction")

_state = {}


def load_production_model():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    champion = client.get_model_version_by_alias(config.MODEL_NAME, "champion")

    model = mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}@champion")
    vectorizer_path = mlflow.artifacts.download_artifacts(f"runs:/{champion.run_id}/tfidf_vectorizer.pkl")
    vectorizer = joblib.load(vectorizer_path)

    _state["model"] = model
    _state["vectorizer"] = vectorizer
    _state["version"] = champion.version
    log.info(f"loaded news-classifier version {champion.version} (run {champion.run_id})")
    return model, vectorizer


def classify_text(text):
    if "model" not in _state:
        load_production_model()
    cleaned = preprocessing.clean_text(text)
    X = _state["vectorizer"].transform([cleaned])
    return _state["model"].predict(X)[0]


def classify_pending():
    if "model" not in _state:
        load_production_model()

    session = db.Session()
    pending = (
        session.query(db.Article)
        .filter(db.Article.status == "processed", db.Article.category.is_(None))
        .all()
    )

    for article in pending:
        X = _state["vectorizer"].transform([article.cleaned_content])
        article.category = _state["model"].predict(X)[0]
        article.status = "classified"

    session.commit()
    session.close()
    log.info(f"classified {len(pending)} pending articles")
    return len(pending)


if __name__ == "__main__":
    load_production_model()
    print("sample prediction:", classify_text("The team celebrated after winning the championship final"))
    classify_pending()
