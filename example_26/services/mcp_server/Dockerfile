# mcp-server: the ShopEasy tools over MCP streamable-http.
#   docker build -t shopeasy-mcp-server services/mcp_server
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY mcp_server/ mcp_server/
# /data: the refund ledger (SQLite). A new named volume takes this folder's owner.
RUN python -c "import os; os.makedirs('/data', exist_ok=True); os.chown('/data', 10001, 10001)"
USER 10001:10001
EXPOSE 8001
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=6 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health/ready', timeout=2).status == 200 else 1)"]
CMD ["python", "-m", "mcp_server"]
