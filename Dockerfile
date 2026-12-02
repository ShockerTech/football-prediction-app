# Read-only API for Hugging Face Spaces (Docker SDK). Listens on 7860, runs as UID 1000.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /home/user/app

COPY --chown=user requirements-api.txt .
RUN pip install --user -r requirements-api.txt

COPY --chown=user app ./app

EXPOSE 7860
CMD ["uvicorn", "app.web:app", "--host", "0.0.0.0", "--port", "7860"]
