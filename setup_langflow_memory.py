#!/usr/bin/env python3
"""
Скрипт создания и настройки Memory Base с LLM-предобработкой в LangFlow 1.14.1.
Основан на примерах преподавателя (Занятие 10-11: 08_langFlow/create_mem.py, create_mem_2.py)
и актуализирован под схему MemoryBaseCreate в LangFlow 1.14.1.

Использование:
    .venv_langflow/bin/python setup_langflow_memory.py --flow-id <UUID>
"""

import argparse
import json
import os
import sys
from typing import Optional

import requests

DEFAULT_FLOW_NAME = "AI Mock Interviewer (LangFlow + FastMCP)"


def _create_session(base_url: str, api_key: str) -> requests.Session:
    session = requests.Session()
    session.headers.update({"Content-Type": "application/json"})
    if api_key:
        session.headers["x-api-key"] = api_key
        return session
    try:
        resp = session.get(f"{base_url.rstrip('/')}/api/v1/auto_login", timeout=15)
        if resp.ok:
            token = session.cookies.get("access_token_lf")
            if token:
                session.headers["Authorization"] = f"Bearer {token}"
    except requests.exceptions.RequestException:
        pass
    return session


def discover_flow_id(session: requests.Session, base_url: str) -> Optional[str]:
    try:
        resp = session.get(f"{base_url.rstrip('/')}/api/v1/flows/", timeout=15)
        resp.raise_for_status()
        for fl in resp.json():
            if fl.get("name") == DEFAULT_FLOW_NAME:
                return fl.get("id")
    except requests.exceptions.RequestException:
        pass
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Create LangFlow Memory Base with LLM preprocessing")
    parser.add_argument("--url", default=os.getenv("LANGFLOW_URL", "http://127.0.0.1:7860"), help="URL сервера LangFlow")
    parser.add_argument("--flow-id", default=os.getenv("LANGFLOW_FLOW_ID", ""), help="UUID потока LangFlow")
    parser.add_argument("--api-key", default=os.getenv("LANGFLOW_API_KEY", ""), help="API-ключ LangFlow (если включен)")
    parser.add_argument("--name", default="candidate_interview_memory", help="Имя Memory Base")
    parser.add_argument(
        "--preproc-model",
        default="gpt-4o-mini",
        help="Имя модели из каталога OpenAI для определения провайдера (фактически идет в локальный шлюз :8081 -> llama-server)",
    )
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2", help="Модель эмбеддингов")
    args = parser.parse_args()

    session = _create_session(args.url, args.api_key)
    flow_id = args.flow_id or discover_flow_id(session, args.url)
    if not flow_id:
        print(
            "❌ Не указан --flow-id и поток не найден на сервере.\n"
            "   Сначала импортируйте поток: .venv_langflow/bin/python run_flow_v7.py --import"
        )
        sys.exit(1)

    endpoint = f"{args.url.rstrip('/')}/api/v1/memories/"

    # Схема соответствует langflow.services.database.models.memory_base.model.MemoryBaseCreate
    payload = {
        "name": args.name,
        "flow_id": flow_id,
        "backend_type": "sqlite",
        "auto_capture": True,
        "threshold": 50,
        "preprocessing": True,
        "preproc_model": args.preproc_model,
        "preproc_instructions": (
            "Извлекай только ключевые технические факты о кандидате: "
            "стек технологий, уровень знаний, сильные стороны и пробелы."
        ),
        "embedding_model": args.embedding_model,
        "embedding_provider": "OpenAI",
    }

    print(f"Отправка запроса на создание Memory Base ({endpoint})...")
    try:
        response = session.post(endpoint, json=payload, timeout=30)
        if response.status_code in (200, 201):
            resp_json = response.json()
            print("✅ Memory Base успешно создана!")
            print(json.dumps(resp_json, indent=2, ensure_ascii=False))
            if resp_json.get("preprocessing") is True:
                print("\n🔥 LLM-предобработка фактов активна.")
            else:
                print("\n⚠️ Память создана, но preprocessing выключен — проверьте настройки провайдера модели.")
        else:
            print(f"❌ Ошибка! Статус-код: {response.status_code}")
            print("Ответ сервера:", response.text)
            print(
                "\n💡 Подсказка: если требуется авторизация или OpenAI-провайдер, передайте --api-key "
                "и убедитесь, что LangFlow запущен с OPENAI_BASE_URL=http://127.0.0.1:8081/v1."
            )
    except requests.exceptions.RequestException as exc:
        print(f"❌ Ошибка сети: {exc}")


if __name__ == "__main__":
    main()
