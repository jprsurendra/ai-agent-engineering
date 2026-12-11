# Test stand-in for the OpenTelemetry Collector (standard library only).
FROM python:3.12-slim
COPY server.py /app/server.py
USER 10001:10001
CMD ["python", "/app/server.py", "4318"]
