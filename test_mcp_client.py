#!/usr/bin/env python3
"""
Клиент проверки FastMCP-сервера (mcp_interview_server.py) по транспорту Streamable HTTP.
Образец из Занятия 10-11 (08_MCP_tools/ex_02_streamable_http_client.py).

Перед запуском:
    .venv_langflow/bin/python mcp_interview_server.py
Запуск теста:
    .venv_langflow/bin/python test_mcp_client.py
"""

import argparse
import asyncio
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def run_check(server_url: str) -> None:
    async with streamablehttp_client(server_url) as (read, write, get_session_id):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print(f"✅ Подключено к {server_url} | Mcp-Session-Id: {get_session_id()}")

            # 1. Список доступных инструментов
            tools_resp = await session.list_tools()
            print(f"\n📋 Инструментов на сервере ({len(tools_resp.tools)}):")
            for t in tools_resp.tools:
                props = list(t.inputSchema.get("properties", {}))
                first_line = (t.description or "").strip().splitlines()[0]
                print(f"  - {t.name}({', '.join(props)}): {first_line}")

            # 2. Чтение профиля кандидата
            prof = await session.call_tool("get_candidate_memory_profile", {})
            print("\n👤 get_candidate_memory_profile ->", prof.content[0].text)

            # 3. Выбор вопроса уровня middle
            q_res = await session.call_tool("fetch_question_by_level", {"level": "middle"})
            print("\n❓ fetch_question_by_level('middle') ->", q_res.content[0].text)

            # 4. Проверка корректного и ошибочного Python-кода
            valid_code = "def square(x: int) -> int:\n    return x * x"
            ast_ok = await session.call_tool("check_python_syntax", {"code": valid_code})
            print("\n🐍 check_python_syntax (valid) ->", ast_ok.content[0].text)

            bad_code = "def broken(:\n    return 1"
            ast_err = await session.call_tool("check_python_syntax", {"code": bad_code})
            print("🐍 check_python_syntax (invalid) ->", ast_err.content[0].text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test client for FastMCP Interview Server")
    parser.add_argument("--url", default="http://127.0.0.1:9000/mcp", help="URL Streamable HTTP MCP endpoint")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    asyncio.run(run_check(args.url))


if __name__ == "__main__":
    main()
