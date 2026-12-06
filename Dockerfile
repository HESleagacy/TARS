FROM python:3.12-slim AS app

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN groupadd --gid 10001 tars && useradd --uid 10001 --gid tars --create-home tars
COPY src src
COPY migrations migrations
COPY alembic.ini pytest.ini ./
COPY tests tests
RUN mkdir /app/output && chown tars:tars /app/output
USER tars
EXPOSE 8000
CMD ["uvicorn", "tars.phase2.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM app AS runtime
