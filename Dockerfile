# The backend with the data pipeline. The website is built and served by Vercel.

FROM python:3.12-slim
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./
ENV STORAGE_DIR=/data PYTHONPATH=/app/backend PYTHONUNBUFFERED=1
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
