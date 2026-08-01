from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from fastapi import FastAPI
from pydantic import BaseModel

from newsclf import db, ingestion, prediction, preprocessing


@asynccontextmanager
async def lifespan(app: FastAPI):
    prediction.load_production_model()
    yield


app = FastAPI(lifespan=lifespan)


class ClassifyRequest(BaseModel):
    text: str


@app.post("/classify")
def classify(req: ClassifyRequest):
    label = prediction.classify_text(req.text)
    return {"label": label}


@app.get("/articles")
def get_articles(category: str | None = None, date: str | None = None):
    session = db.Session()
    query = session.query(db.Article)

    if category:
        query = query.filter(db.Article.category == category)
    if date:
        day = datetime.strptime(date, "%Y-%m-%d").date()
        query = query.filter(db.Article.published_at >= day, db.Article.published_at < day + timedelta(days=1))

    articles = query.order_by(db.Article.published_at.desc()).limit(200).all()
    session.close()

    return [
        {
            "id": a.id,
            "title": a.title,
            "url": a.url,
            "category": a.category,
            "status": a.status,
            "published_at": a.published_at,
        }
        for a in articles
    ]


@app.post("/internal/run-ingestion")
def run_ingestion():
    new_articles = ingestion.run()
    return {"new_articles": new_articles}


@app.post("/internal/run-preprocessing")
def run_preprocessing():
    return preprocessing.run()


@app.post("/internal/run-classification")
def run_classification():
    classified = prediction.classify_pending()
    return {"classified": classified}
