from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from newsclf import config

engine = create_engine(config.DATABASE_URL)
Session = sessionmaker(bind=engine)
Base = declarative_base()


def utcnow():
    return datetime.now(timezone.utc)


class Article(Base):
    __tablename__ = "article"

    id = Column(Integer, primary_key=True)
    source_type = Column(String, nullable=False)  # "rss" or "telegram"
    source_name = Column(String, nullable=False)
    url = Column(String, unique=True, nullable=False)
    title = Column(Text)
    content = Column(Text)
    cleaned_content = Column(Text)
    published_at = Column(DateTime)
    fetched_at = Column(DateTime, default=utcnow)
    status = Column(String, default="raw")
    category = Column(String, nullable=True)
    created_at = Column(DateTime, default=utcnow)


def init_db():
    Base.metadata.create_all(engine)


if __name__ == "__main__":
    init_db()
    print("article table ready")
