#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export LANGFLOW_AUTO_LOGIN=true
export LANGFLOW_SSRF_PROTECTION_ENABLED=true
export LANGFLOW_SSRF_ALLOWED_HOSTS="127.0.0.1,localhost"
export LANGFLOW_PROVIDER_CREDENTIAL_ALLOWED_HOSTS="http://127.0.0.1,http://127.0.0.1:8081,http://localhost,http://localhost:8081"
export LANGFLOW_RESTRICT_LOCAL_FILE_ACCESS=false
export OPENAI_BASE_URL="http://127.0.0.1:8081/v1"
export OPENAI_API_KEY="not-needed"
export LANGFLOW_DO_NOT_TRACK=true

echo "🚀 Запуск LangFlow с доступом к локальному шлюзу ($OPENAI_BASE_URL)..."
exec .venv_langflow/bin/langflow run --host 127.0.0.1 --port 7860
