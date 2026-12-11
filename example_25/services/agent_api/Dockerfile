# agent-api: the HTTP front of the support agent.
#   docker build -t shopeasy-agent-api services/agent_api
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY agent_api/ agent_api/
USER 10001:10001
EXPOSE 8000
# LIVENESS here: Docker restarts a dead process. Readiness (/health/ready) is for traffic.
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=6 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2).status == 200 else 1)"]
CMD ["python", "-m", "agent_api"]
