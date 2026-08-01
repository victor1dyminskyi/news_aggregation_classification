import logging
import time
from datetime import datetime, timezone

import feedparser
from telethon.sync import TelegramClient

from newsclf import config, db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingestion")


def fetch_rss(feed):
    parsed = feedparser.parse(feed["url"])
    articles = []
    for entry in parsed.entries:
        url = entry.get("link")
        if not url:
            continue
        if entry.get("published_parsed"):
            published_at = datetime.fromtimestamp(time.mktime(entry.published_parsed), tz=timezone.utc)
        else:
            published_at = None
        articles.append({
            "source_type": "rss",
            "source_name": feed["name"],
            "url": url,
            "title": entry.get("title", ""),
            "content": entry.get("summary", ""),
            "published_at": published_at,
        })
    return articles


def fetch_telegram(channel, limit=50):
    articles = []
    with TelegramClient(config.TELEGRAM_SESSION_NAME, config.TELEGRAM_API_ID, config.TELEGRAM_API_HASH) as client:
        for msg in client.iter_messages(channel, limit=limit):
            if not msg.text:
                continue
            articles.append({
                "source_type": "telegram",
                "source_name": channel,
                "url": f"https://t.me/{channel}/{msg.id}",
                "title": msg.text[:120],
                "content": msg.text,
                "published_at": msg.date,
            })
    return articles


def save_articles(articles):
    if not articles:
        return 0

    urls = [a["url"] for a in articles]
    session = db.Session()
    existing = {row[0] for row in session.query(db.Article.url).filter(db.Article.url.in_(urls)).all()}

    new_count = 0
    for a in articles:
        if a["url"] in existing:
            continue
        session.add(db.Article(**a))
        existing.add(a["url"])
        new_count += 1

    session.commit()
    session.close()
    return new_count


def run():
    sources = config.load_sources()
    total_new = 0

    for feed in sources.get("rss_feeds", []):
        try:
            articles = fetch_rss(feed)
            new_count = save_articles(articles)
            total_new += new_count
            log.info(f"{feed['name']}: fetched {len(articles)}, {new_count} new")
        except Exception as e:
            log.warning(f"{feed['name']} failed: {e}")

    for channel in sources.get("telegram_channels", []):
        try:
            articles = fetch_telegram(channel)
            new_count = save_articles(articles)
            total_new += new_count
            log.info(f"telegram/{channel}: fetched {len(articles)}, {new_count} new")
        except Exception as e:
            log.warning(f"telegram/{channel} failed: {e}")

    log.info(f"done, {total_new} new articles total")
    return total_new


if __name__ == "__main__":
    run()
