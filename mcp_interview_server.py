#!/usr/bin/env python3
"""
MCP-сервер для AI Mock Interviewer на базе FastMCP.
Лабораторная работа №7 (Модули 08–11: MCP Tools + LangFlow).

Предоставляет инструменты предыдущих лабораторных работ по протоколу MCP:
1. fetch_question_by_level       — выбор вопроса из memory_v7.json с учетом уровня
2. get_topic_hint                — методическая подсказка по question_id
3. check_python_syntax           — AST-анализ корректности кода Python
4. record_score_and_adapt_level  — сохранение балла и пересчет уровня кандидата
5. save_candidate_fact           — сохранение факта о кандидате с дедупликацией
6. get_candidate_memory_profile  — чтение текущего профиля и статистики

По умолчанию использует актуальный транспорт Streamable HTTP (http://127.0.0.1:9000/mcp).
ВНИМАНИЕ: в stdout нельзя выводить print(), так как stdout зарезервирован для stdio JSON-RPC.
"""

import argparse
import ast
import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict

from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent
MEMORY_FILE = BASE_DIR / "memory_v7.json"


def _load_memory() -> Dict[str, Any]:
    if not MEMORY_FILE.exists():
        return {
            "candidate": {
                "name": "Виктор",
                "target_role": "Python Developer",
                "current_level": "middle",
                "skills": ["Python", "SQL", "Алгоритмы", "FastAPI"],
                "extracted_facts": [],
            },
            "completed_questions": {},
            "question_bank": {},
            "session_meta": {"last_updated": None, "total_turns": 0},
        }
    with MEMORY_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_memory(data: Dict[str, Any]) -> None:
    data.setdefault("session_meta", {})["last_updated"] = datetime.datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    with MEMORY_FILE.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def create_server(host: str = "127.0.0.1", port: int = 9000) -> FastMCP:
    mcp = FastMCP("AI Mock Interviewer MCP", host=host, port=port)

    @mcp.tool()
    def fetch_question_by_level(level: str = "middle") -> str:
        """Выбирает следующий непройденный вопрос из memory_v7.json под уровень кандидата.

        Args:
            level: Целевой уровень сложности ('junior', 'middle' или 'senior').
        """
        data = _load_memory()
        completed = set(data.get("completed_questions", {}).keys())
        bank = data.get("question_bank", {})
        target = level.lower()
        order = [target] + [lvl for lvl in ["middle", "senior", "junior"] if lvl != target]

        for lvl in order:
            for q in bank.get(lvl, []):
                if q.get("id") not in completed:
                    return json.dumps(q, ensure_ascii=False)
        return json.dumps({"status": "ALL_COMPLETED"}, ensure_ascii=False)

    @mcp.tool()
    def get_topic_hint(question_id: str) -> str:
        """Возвращает методическую подсказку по идентификатору вопроса (question_id).

        Args:
            question_id: Идентификатор вопроса (например, 'mid_gil_threading').
        """
        data = _load_memory()
        bank = data.get("question_bank", {})
        for lvl_questions in bank.values():
            for q in lvl_questions:
                if q.get("id") == question_id:
                    hint = q.get("hint", "Разбейте тему на базовые механизмы.")
                    return f"Подсказка по теме '{q.get('topic', question_id)}': {hint}"
        return "Подсказка не найдена: уточните идентификатор вопроса или сформулируйте вопрос своими словами."

    @mcp.tool()
    def check_python_syntax(code: str) -> str:
        """Проверяет синтаксис фрагмента кода Python через AST-парсер.

        Args:
            code: Исходный код Python (можно в markdown-блоке ```python ... ```).
        """
        cleaned = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip(), flags=re.MULTILINE)
        try:
            tree = ast.parse(cleaned)
            features = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    features.append(f"функция '{node.name}'")
                elif isinstance(node, ast.ClassDef):
                    features.append(f"класс '{node.name}'")
                elif isinstance(node, ast.Try):
                    features.append("блок try/except")
                elif isinstance(node, ast.Return):
                    features.append("оператор return")
            feat_str = ", ".join(dict.fromkeys(features)) if features else "базовые инструкции"
            return f"AST-проверка пройдена: синтаксис Python корректен ({feat_str})."
        except SyntaxError as err:
            return f"AST-ошибка в строке {err.lineno}: {err.msg}."

    @mcp.tool()
    def record_score_and_adapt_level(
        question_id: str,
        score: int,
        feedback: str,
        user_answer: str,
    ) -> str:
        """Сохраняет оценку в memory_v7.json и адаптирует уровень кандидата.

        Args:
            question_id: Идентификатор вопроса.
            score: Оценка от 1 до 10.
            feedback: Краткий комментарий по ответу.
            user_answer: Текст ответа кандидата.
        """
        data = _load_memory()
        cand = data.setdefault("candidate", {})
        old_level = cand.get("current_level", "middle").lower()
        levels = ["junior", "middle", "senior"]
        idx = levels.index(old_level) if old_level in levels else 1
        clamped_score = max(1, min(10, int(score)))

        if clamped_score >= 8 and idx < 2:
            new_level = levels[idx + 1]
        elif clamped_score <= 4 and idx > 0:
            new_level = levels[idx - 1]
        else:
            new_level = old_level

        cand["current_level"] = new_level
        data.setdefault("completed_questions", {})[question_id] = {
            "score": clamped_score,
            "feedback": feedback,
            "user_answer": user_answer[:300],
            "level_transition": f"{old_level} -> {new_level}",
            "completed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        _save_memory(data)

        return json.dumps({
            "question_id": question_id,
            "score": clamped_score,
            "old_level": old_level,
            "new_level": new_level,
            "total_completed": len(data["completed_questions"]),
        }, ensure_ascii=False)

    @mcp.tool()
    def save_candidate_fact(fact: str, category: str = "general") -> str:
        """Сохраняет извлеченный LLM факт о кандидате в долговременную память (memory_v7.json).

        Args:
            fact: Краткая формулировка факта (навык, пробел, опыт).
            category: Категория факта (например, 'skill', 'gap', 'experience').
        """
        cleaned_fact = fact.strip()
        if not cleaned_fact:
            return json.dumps({"saved": False, "reason": "Пустой факт"}, ensure_ascii=False)

        data = _load_memory()
        cand = data.setdefault("candidate", {})
        facts = cand.setdefault("extracted_facts", [])

        for existing in facts:
            if existing.get("fact", "").lower() == cleaned_fact.lower():
                return json.dumps({"saved": False, "reason": "Факт уже сохранен", "count": len(facts)}, ensure_ascii=False)

        entry = {
            "category": category.strip() or "general",
            "fact": cleaned_fact,
            "saved_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        facts.append(entry)
        _save_memory(data)
        return json.dumps({"saved": True, "entry": entry, "count": len(facts)}, ensure_ascii=False)

    @mcp.tool()
    def get_candidate_memory_profile() -> str:
        """Возвращает текущий профиль кандидата, адаптивный уровень, пройденные темы и факты."""
        data = _load_memory()
        cand = data.get("candidate", {})
        completed = data.get("completed_questions", {})
        return json.dumps({
            "name": cand.get("name", "Виктор"),
            "target_role": cand.get("target_role", "Python Developer"),
            "current_level": cand.get("current_level", "middle"),
            "skills": cand.get("skills", []),
            "extracted_facts": cand.get("extracted_facts", []),
            "completed_count": len(completed),
            "completed_ids": list(completed.keys()),
        }, ensure_ascii=False)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="FastMCP Server for AI Mock Interviewer")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "sse", "stdio"],
        default="streamable-http",
        help="Транспорт MCP-сервера (по умолчанию streamable-http).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Хост HTTP-сервера.")
    parser.add_argument("--port", type=int, default=9000, help="Порт HTTP-сервера.")
    args = parser.parse_args()

    mcp = create_server(host=args.host, port=args.port)
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
