# The fake model server for tests (standard library only): stands in for Ollama.
FROM python:3.12-slim
COPY server.py /app/server.py
USER 10001:10001
CMD ["python", "/app/server.py", "11434"]
