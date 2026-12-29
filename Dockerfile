FROM python:3.12-slim

WORKDIR /app
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY app ./app
COPY data ./data
COPY web ./web

ENV VECTOR_STORE=memory
ENV EMBEDDING_MODE=local
ENV ANSWER_MODE=local
ENV PORT=8002

EXPOSE 8002
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8002}"]
