import logging
import re

from newsclf import db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("preprocessing")

HTML_TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"http\S+|www\.\S+")
EMOJI = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]+"
)
NON_LETTERS = re.compile(r"[^a-z\s]")
EXTRA_SPACE = re.compile(r"\s+")


def clean_text(text):
    text = text.lower()
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    text = EMOJI.sub(" ", text)
    text = NON_LETTERS.sub(" ", text)
    text = EXTRA_SPACE.sub(" ", text).strip()
    return text


def run():
    session = db.Session()
    raw_articles = session.query(db.Article).filter(db.Article.status == "raw").all()

    processed = 0
    failed = 0
    for article in raw_articles:
        cleaned = clean_text(article.content or "")
        if not cleaned:
            article.status = "failed"
            failed += 1
            continue
        article.cleaned_content = cleaned
        article.status = "processed"
        processed += 1

    session.commit()
    session.close()
    log.info(f"done: {processed} processed, {failed} failed")
    return {"processed": processed, "failed": failed}


if __name__ == "__main__":
    run()
