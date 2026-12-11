# The sandbox image for the "docker" level: Python + pandas + numpy, nothing else.
#   docker build -t agent24-sandbox sandbox/
# It holds NO code of ours: agent/runner.py mounts harness.py, the data and the model's code
# read-only for each run, and starts it with --network none, --read-only, --user 65534, ...
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install "pandas==3.0.5" "numpy==2.5.3"
USER 65534:65534
