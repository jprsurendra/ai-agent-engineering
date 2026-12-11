# analytics: example 24's data agent for STAFF questions, in its own locked box.
#   - no secrets, no tokens: nothing to steal for code that escapes the sandbox
#   - the order data is part of the image (read-only root filesystem)
#   - only /tmp is writable (a small tmpfs in compose) for the sandbox's run folders
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY agent/ agent/
COPY llm/ llm/
COPY dataset/ dataset/
COPY analytics_api/ analytics_api/
USER 10001:10001
EXPOSE 8002
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=6 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8002/health/live', timeout=2).status == 200 else 1)"]
CMD ["python", "-m", "analytics_api"]
