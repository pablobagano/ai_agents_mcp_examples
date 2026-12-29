# Build from the repository root: docker build -f ch7/Dockerfile -t ch7-mcp .
FROM python:3.13-slim
WORKDIR /app

RUN pip install --no-cache-dir \
    "mcp[cli]>=2.0.0,<3" \
    "starlette>=0.48.0" \
    "uvicorn>=0.38.0"

COPY ch7/server.py /app/server.py
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
