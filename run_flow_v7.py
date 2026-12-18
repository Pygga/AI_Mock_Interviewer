#!/usr/bin/env python3
"""
REST API клиент для импорта, запуска и тестирования потока LangFlow (ЛР №7).
Основан на примере Занятия 10-11 (08_langFlow/run_flow_1.py).

Примеры использования:
  1. Импортировать поток langflow_interview_agent.json в запущенный LangFlow:
     .venv_langflow/bin/python run_flow_v7.py --import

  2. Авто-демонстрация (консультация RAG + оценка ответа с кодом через MCP):
     .venv_langflow/bin/python run_flow_v7.py --demo

  3. Интерактивный чат с потоком:
     .venv_langflow/bin/python run_flow_v7.py
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import requests

BASE_DIR = Path(__file__).resolve().parent
FLOW_JSON_PATH = BASE_DIR / "langflow_interview_agent.json"
DEFAULT_FLOW_NAME = "AI Mock Interviewer (LangFlow + FastMCP)"


def _create_session(base_url: str, api_key: str) -> requests.Session:
    """Создает HTTP-сессию с поддержкой x-api-key или куки /api/v1/auto_login."""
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


def import_flow(session: requests.Session, base_url: str) -> Optional[str]:
    """Импортирует langflow_interview_agent.json через POST /api/v1/flows/ и возвращает UUID."""
    if not FLOW_JSON_PATH.exists():
        print(f"❌ Файл потока не найден: {FLOW_JSON_PATH}")
        return None

    with FLOW_JSON_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    url = f"{base_url.rstrip('/')}/api/v1/flows/"
    try:
        resp = session.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        created = resp.json()
        flow_id = created.get("id")
        print(f"✅ Поток успешно импортирован в LangFlow! FLOW_ID: {flow_id}")
        return flow_id
    except requests.exceptions.RequestException as exc:
        print(f"❌ Ошибка при импорте потока: {exc}")
        if getattr(exc, "response", None) is not None:
            print("   Ответ сервера:", exc.response.text[:400])
        return None


def discover_flow_id(
    session: requests.Session,
    base_url: str,
    flow_name: str = DEFAULT_FLOW_NAME,
) -> Optional[str]:
    """Автоматически находит UUID потока по имени через GET /api/v1/flows/."""
    url = f"{base_url.rstrip('/')}/api/v1/flows/"
    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        flows = resp.json()
        if isinstance(flows, list):
            for fl in flows:
                if fl.get("name") == flow_name:
                    return fl.get("id")
        return None
    except requests.exceptions.RequestException:
        return None


def patch_flow_inplace(session: requests.Session, base_url: str, flow_id: str) -> bool:
    """Обновляет api_key и шаблон Parser-rag в уже существующем потоке без потери настроек UI."""
    url = f"{base_url.rstrip('/')}/api/v1/flows/{flow_id}"
    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        flow_obj = resp.json()
    except requests.exceptions.RequestException as exc:
        print(f"❌ Не удалось получить поток {flow_id}: {exc}")
        return False

    flow_data = flow_obj.get("data") or {}
    updated_nodes = []

    for node in flow_data.get("nodes", []):
        node_data = node.get("data") or {}
        tmpl = (node_data.get("node") or {}).get("template") or {}
        label = (node_data.get("node") or {}).get("display_name") or node.get("id")

        api_key_field = tmpl.get("api_key")
        if isinstance(api_key_field, dict) and api_key_field.get("value") == "not-needed":
            api_key_field["value"] = ""
            updated_nodes.append(f"{label} (api_key -> '')")

        is_rag_parser = node.get("id") == "Parser-rag" or label == "Парсер RAG-контекста"
        pattern_field = tmpl.get("pattern")
        if is_rag_parser and isinstance(pattern_field, dict) and pattern_field.get("value") == "{text}":
            pattern_field["value"] = "{content}"
            updated_nodes.append(f"{label} (pattern -> '{{content}}')")

    if not updated_nodes:
        print("ℹ️ Изменения не требуются — все узлы уже корректны.")
        return True

    try:
        patch_resp = session.patch(url, json={"data": flow_data}, timeout=30)
        patch_resp.raise_for_status()
    except requests.exceptions.RequestException as exc:
        print(f"❌ Не удалось обновить поток {flow_id}: {exc}")
        if getattr(exc, "response", None) is not None:
            print("   Ответ сервера:", exc.response.text[:400])
        return False

    print(f"✅ Поток {flow_id} успешно обновлён! Исправлено полей ({len(updated_nodes)}):")
    for item in updated_nodes:
        print(f"   - {item}")
    return True


def _extract_reply_text(data: Dict[str, Any]) -> str:
    """Извлекает непустой текст ответа из активной ветки ChatOutput / TextOutput."""
    for outer in data.get("outputs", []):
        for inner in outer.get("outputs", []):
            results = inner.get("results", {})
            msg = results.get("message") or results.get("text")
            if isinstance(msg, dict):
                txt = msg.get("text") or msg.get("message")
                if txt and str(txt).strip():
                    return str(txt).strip()
            elif isinstance(msg, str) and msg.strip():
                return msg.strip()
    return "[Не удалось извлечь текст ответа]\n" + json.dumps(data, indent=2, ensure_ascii=False)[:1500]


def run_flow_once(
    session: requests.Session,
    base_url: str,
    flow_id: str,
    text: str,
    session_id: str = "interview-session-v7",
    input_type: str = "chat",
    output_type: str = "chat",
) -> str:
    """Выполняет один запрос к потоку LangFlow через /api/v1/run/{flow_id}."""
    url = f"{base_url.rstrip('/')}/api/v1/run/{flow_id}?stream=false"
    payload = {
        "input_value": text,
        "input_type": input_type,
        "output_type": output_type,
        "session_id": session_id,
    }
    resp = session.post(url, json=payload, timeout=180)
    resp.raise_for_status()
    return _extract_reply_text(resp.json())


def main() -> None:
    parser = argparse.ArgumentParser(description="LangFlow REST API Client for AI Mock Interviewer (Lab 7)")
    parser.add_argument("--url", default=os.getenv("LANGFLOW_URL", "http://127.0.0.1:7860"), help="URL сервера LangFlow")
    parser.add_argument("--flow-id", default=os.getenv("LANGFLOW_FLOW_ID", ""), help="UUID потока в LangFlow")
    parser.add_argument("--api-key", default=os.getenv("LANGFLOW_API_KEY", ""), help="API-ключ LangFlow (если включен)")
    parser.add_argument("--session-id", default="interview-session-v7", help="ID сессии диалога")
    parser.add_argument("--import", dest="do_import", action="store_true", help="Импортировать langflow_interview_agent.json")
    parser.add_argument(
        "--patch-flow",
        action="store_true",
        help="Исправить api_key и шаблон Parser-rag в уже импортированном потоке без потери настроек",
    )
    parser.add_argument("--demo", action="store_true", help="Запустить 2-шаговый демо-сценарий (CONSULT + EVAL)")
    parser.add_argument("--batch", action="store_true", help="Запустить ветку пакетной оценки Batch Run (output_type=text)")
    args = parser.parse_args()

    session = _create_session(args.url, args.api_key)

    if args.do_import:
        created_id = import_flow(session, args.url)
        if created_id and not args.flow_id:
            args.flow_id = created_id
        if not (args.demo or args.batch):
            return

    flow_id = args.flow_id or discover_flow_id(session, args.url)
    if not flow_id:
        print(
            "❌ Не указан --flow-id и не удалось найти поток автоматически.\n"
            "   Убедитесь, что LangFlow запущен на http://127.0.0.1:7860, и выполните:\n"
            "   .venv_langflow/bin/python run_flow_v7.py --import"
        )
        sys.exit(1)

    print(f"🔗 Используется LangFlow ({args.url}) | FLOW_ID: {flow_id}")

    if args.patch_flow:
        ok = patch_flow_inplace(session, args.url, flow_id)
        if not ok:
            sys.exit(1)
        if not (args.demo or args.batch):
            return

    if args.batch:
        print("\n📦 Запуск пакетной оценки (Batch Run)...")
        try:
            reply = run_flow_once(
                session, args.url, flow_id,
                text="run batch evaluation",
                session_id=args.session_id,
                input_type="text",
                output_type="text",
            )
            print("\n=== ОТЧЕТ BATCH RUN ===\n" + reply)
        except requests.exceptions.RequestException as exc:
            print(f"❌ Ошибка запроса Batch Run: {exc}")
        return

    if args.demo:
        demo_prompts = [
            (
                "ШАГ 1 (Ветка CONSULT -> Knowledge RAG)",
                "А как правильно? Объясни разницу между WHERE и HAVING в SQL и почему LIKE '%abc' не использует B-Tree индекс.",
            ),
            (
                "ШАГ 2 (Ветка EVAL -> Agent + FastMCP Tools)",
                "GIL в CPython защищает Reference Counting и мешает в CPU-bound задачах, а в I/O-bound отпускается.\n"
                "def calc(n: int) -> int:\n"
                "    return sum(i * i for i in range(n))",
            ),
        ]
        for label, prompt_text in demo_prompts:
            print(f"\n{'=' * 70}\n▶ {label}\nКандидат > {prompt_text}\n")
            try:
                reply = run_flow_once(session, args.url, flow_id, prompt_text, session_id=args.session_id)
                print(f"Интервьюер > {reply}")
            except requests.exceptions.RequestException as exc:
                print(f"❌ Ошибка запроса к LangFlow: {exc}")
        return

    print("\n💬 Интерактивный режим (введите 'выход' для завершения):")
    while True:
        try:
            user_text = input("\nКандидат > ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not user_text:
            continue
        if user_text.lower() in {"выход", "exit", "quit", "q"}:
            break
        try:
            reply = run_flow_once(session, args.url, flow_id, user_text, session_id=args.session_id)
            print(f"\nИнтервьюер > {reply}")
        except requests.exceptions.RequestException as exc:
            print(f"❌ Ошибка запроса: {exc}")


if __name__ == "__main__":
    main()
