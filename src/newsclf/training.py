import logging
import zipfile

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import requests
from mlflow.tracking import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from newsclf import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("training")

DATA_DIR = config.BASE_DIR / "data"
BBC_ZIP_URL = "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip"
BBC_DIR = DATA_DIR / "bbc"
AG_NEWS_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"
AG_NEWS_CSV = DATA_DIR / "ag_news_test.csv"

# AG News only shares these 3 categories with BBC - the rest (politics,
# entertainment, World) have no counterpart so can't be cross-validated.
AG_NEWS_LABELS = {1: None, 2: "sport", 3: "business", 4: "tech"}

ARTIFACT_DIR = config.BASE_DIR / "mlartifacts"

MODELS = {
    "logistic_regression": OneVsRestClassifier(LogisticRegression(max_iter=1000)),
    "naive_bayes": MultinomialNB(),
    "svm": LinearSVC(),
}


def download_file(url, dest):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"downloading {url}")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    dest.write_bytes(response.content)


def load_bbc():
    if not BBC_DIR.exists():
        zip_path = DATA_DIR / "bbc-fulltext.zip"
        download_file(BBC_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)

    rows = []
    for category_dir in sorted(BBC_DIR.glob("*")):
        if not category_dir.is_dir():
            continue
        for txt_file in category_dir.glob("*.txt"):
            text = txt_file.read_text(encoding="latin-1")
            rows.append({"text": text, "label": category_dir.name})

    return pd.DataFrame(rows)


def load_ag_news_validation():
    download_file(AG_NEWS_URL, AG_NEWS_CSV)

    df = pd.read_csv(AG_NEWS_CSV, header=None, names=["class_id", "title", "description"])
    df["label"] = df["class_id"].map(AG_NEWS_LABELS)
    df = df.dropna(subset=["label"])
    df["text"] = df["title"] + " " + df["description"]
    return df[["text", "label"]]


def get_champion_metric(client):
    try:
        champion = client.get_model_version_by_alias(config.MODEL_NAME, "champion")
    except Exception:
        return None
    run = client.get_run(champion.run_id)
    return run.data.metrics.get("bbc_test_f1_weighted")


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }


def plot_confusion_matrix(y_true, y_pred, labels, path):
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    threshold = matrix.max() / 2
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if matrix[i, j] > threshold else "black"
            ax.text(j, i, matrix[i, j], ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("news-classification")
    ARTIFACT_DIR.mkdir(exist_ok=True)

    bbc = load_bbc()
    train_df, test_df = train_test_split(bbc, test_size=0.2, stratify=bbc["label"], random_state=42)
    ag_df = load_ag_news_validation()

    vectorizer = TfidfVectorizer(stop_words="english")
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])
    X_ag = vectorizer.transform(ag_df["text"])

    vectorizer_path = ARTIFACT_DIR / "tfidf_vectorizer.pkl"
    joblib.dump(vectorizer, vectorizer_path)

    labels = sorted(bbc["label"].unique())
    results = []

    for name, model in MODELS.items():
        with mlflow.start_run(run_name=name) as run_ctx:
            model.fit(X_train, train_df["label"])
            test_pred = model.predict(X_test)
            ag_pred = model.predict(X_ag)

            test_metrics = evaluate(test_df["label"], test_pred)
            ag_metrics = evaluate(ag_df["label"], ag_pred)

            mlflow.log_param("model", name)
            mlflow.log_metric("bbc_test_accuracy", test_metrics["accuracy"])
            mlflow.log_metric("bbc_test_f1_weighted", test_metrics["f1_weighted"])
            mlflow.log_metric("ag_news_accuracy", ag_metrics["accuracy"])
            mlflow.log_metric("ag_news_f1_weighted", ag_metrics["f1_weighted"])

            cm_path = ARTIFACT_DIR / f"confusion_matrix_{name}.png"
            plot_confusion_matrix(test_df["label"], test_pred, labels, cm_path)
            mlflow.log_artifact(str(cm_path))
            mlflow.log_artifact(str(vectorizer_path))
            mlflow.sklearn.log_model(model, name="model")

            log.info(f"{name}: bbc_f1={test_metrics['f1_weighted']:.3f} ag_f1={ag_metrics['f1_weighted']:.3f}")

            results.append({
                "name": name,
                "run_id": run_ctx.info.run_id,
                "ag_accuracy": ag_metrics["accuracy"],
                "ag_f1_weighted": ag_metrics["f1_weighted"],
                **test_metrics,
            })

    best = max(results, key=lambda r: r["f1_weighted"])
    model_version = mlflow.register_model(f"runs:/{best['run_id']}/model", config.MODEL_NAME)

    client = MlflowClient()
    champion_metric = get_champion_metric(client)

    if champion_metric is None or best["f1_weighted"] > champion_metric:
        client.set_registered_model_alias(config.MODEL_NAME, "champion", model_version.version)
        log.info(f"new champion: {best['name']} (bbc_f1_weighted={best['f1_weighted']:.3f})")
    else:
        log.info(
            f"kept existing champion (bbc_f1_weighted={champion_metric:.3f}); "
            f"candidate {best['name']} only scored {best['f1_weighted']:.3f}"
        )

    print("\nmodel bbc_acc  bbc_f1  ag_acc  ag_f1")
    for r in results:
        print(f"{r['name']:20s} {r['accuracy']:.3f}    {r['f1_weighted']:.3f}   {r['ag_accuracy']:.3f}   {r['ag_f1_weighted']:.3f}")
    print(f"\nbest: {best['name']}")


if __name__ == "__main__":
    run()
