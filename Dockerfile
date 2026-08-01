FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /Users/viktordyminskyi/Documents/vic/UCU/Data Science 2025 - 2027/Mlops/Final Project

COPY pyproject.toml uv.lock ./
COPY src/ src/

RUN uv sync --frozen

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "newsclf.api:app", "--host", "0.0.0.0", "--port", "8000"]
