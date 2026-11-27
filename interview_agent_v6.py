#!/usr/bin/env python3
"""
AI Mock Interviewer v6.0 (LangGraph + RAG + ToolNode + InMemorySaver)
Лабораторная работа №6 (Занятие 07) по курсу «LLM-агенты: от первого запроса до HARNESS».

Весь цикл собеседования из ЛР 5 перенесен внутрь циклического графа состояний LangGraph:
1. State (InterviewState): единое типизированное состояние с add_messages для LLM + ToolNode.
2. Nodes: select_question, ask_candidate, classify_input, tools (ToolNode),
   query_expansion, rag_retrieve, 6 специализированных узлов ответа,
   update_memory_and_render и finish_interview.
3. Edges & Routers: условные переходы route_after_select, route_after_ask,
   route_after_classify, route_by_intent_and_level и циклический возврат route_next_turn
   (либо к следующему вопросу, либо к повторной попытке на том же вопросе).
4. Память и RAG: InMemorySaver checkpointer + HybridFileMemory (memory_v6.json, Window k=2, Summary)
   + ChromaDB / SentenceTransformers + Query Expansion.
5. Режимы запуска: интерактивный цикл, --demo и --graph (Mermaid / ASCII / PNG).
"""

import ast
import datetime
import json
import os
import re
import select
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Tuple, TypedDict

from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver

try:
    import chromadb
    from langchain_chroma import Chroma
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

MEMORY_FILE = "memory_v6.json"
KB_FILE = "knowledge_base.json"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "interview_knowledge_base"
GRAPH_PNG_FILE = "langgraph_v6.png"


# ===========================================================================
# 1. EMBEDDINGS И РЕТРИВЕР RAG (ChromaDB + SentenceTransformers)
# ===========================================================================
class LocalSTEmbeddings(Embeddings):
    """Локальные эмбеддинги на базе SentenceTransformer ('all-MiniLM-L6-v2')."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], normalize_embeddings=True).tolist()[0]


class TechnicalRAGRetriever:
    """Управление векторной базой знаний ChromaDB (с fallback на косинусный поиск numpy)."""

    def __init__(self, kb_path: str = KB_FILE, persist_dir: str = CHROMA_DIR):
        self.kb_path = Path(kb_path)
        self.persist_dir = persist_dir
        self.embeddings = LocalSTEmbeddings("all-MiniLM-L6-v2")
        self.vectorstore = None
        self.raw_docs: List[Document] = []
        self.doc_embeddings: List[List[float]] = []
        self._init_vectorstore()

    def _load_kb_documents(self) -> List[Document]:
        if not self.kb_path.exists():
            return []
        with self.kb_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        docs: List[Document] = []
        for item in data:
            rubric = item.get("evaluation_rubric", {})
            rubric_str = (
                f"\nКритерии эталонного ответа: Отлично: {rubric.get('excellent', '')}. "
                f"Допустимо: {rubric.get('acceptable', '')}. "
                f"Слабо: {rubric.get('poor', '')}"
            ) if rubric else ""

            full_text = (
                f"ТЕМА: {item.get('topic')}\n"
                f"ДОКУМЕНТ: {item.get('title')}\n\n"
                f"{item.get('content')}{rubric_str}"
            )
            metadata = {
                "id": item.get("id"),
                "topic": item.get("topic"),
                "title": item.get("title"),
                "tags": ", ".join(item.get("tags", [])),
            }
            docs.append(Document(page_content=full_text, metadata=metadata))
        return docs

    def _init_vectorstore(self) -> None:
        raw_docs = self._load_kb_documents()
        if CHROMA_AVAILABLE:
            client = chromadb.PersistentClient(path=self.persist_dir)
            self.vectorstore = Chroma(
                client=client,
                collection_name=COLLECTION_NAME,
                embedding_function=self.embeddings,
            )
            coll = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            if coll.count() == 0 and raw_docs:
                self.vectorstore.add_documents(raw_docs)
        else:
            self.raw_docs = raw_docs
            self.doc_embeddings = (
                self.embeddings.embed_documents([d.page_content for d in raw_docs])
                if raw_docs else []
            )

    def retrieve(self, query: str, top_k: int = 2) -> List[Tuple[Document, float]]:
        """Возвращает top_k документов и оценку их семантической близости."""
        if self.vectorstore is not None:
            return self.vectorstore.similarity_search_with_relevance_scores(query, k=top_k)

        import numpy as np
        if not self.raw_docs:
            return []
        q_emb = np.array(self.embeddings.embed_query(query))
        scores = [float(np.dot(q_emb, np.array(d_emb))) for d_emb in self.doc_embeddings]
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.raw_docs[i], sc) for i, sc in indexed]

    def format_context(self, scored_docs: List[Tuple[Document, float]]) -> str:
        if not scored_docs:
            return "В базе знаний нет релевантных материалов по данному вопросу."
        parts = []
        for i, (doc, score) in enumerate(scored_docs, 1):
            title = doc.metadata.get("title", f"Документ {i}")
            topic = doc.metadata.get("topic", "Общее")
            parts.append(f"[{i}] {title} (Сходство: {score:.3f} | Раздел: {topic}):\n{doc.page_content}")
        return "\n\n" + ("\n" + "─" * 40 + "\n").join(parts)


# ===========================================================================
# 2. МНОГОУРОВНЕВАЯ ПАМЯТЬ (Window k=2 + Summary + File Facts)
# ===========================================================================
class InterviewBufferWindowMemory:
    """Оконная память на базе InMemoryChatMessageHistory (последние k пар реплик)."""

    def __init__(self, k: int = 2, initial_pairs: Optional[List[Dict[str, str]]] = None):
        self.k = k
        self.chat_memory = InMemoryChatMessageHistory()
        if initial_pairs:
            for pair in initial_pairs[-self.k:]:
                self.chat_memory.add_user_message(pair.get("input", ""))
                self.chat_memory.add_ai_message(pair.get("output", ""))

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        self.chat_memory.add_user_message(str(inputs.get("input", "")))
        self.chat_memory.add_ai_message(str(outputs.get("output", "")))
        max_msgs = self.k * 2
        if len(self.chat_memory.messages) > max_msgs:
            self.chat_memory.messages = self.chat_memory.messages[-max_msgs:]

    def load_memory_variables(self) -> Dict[str, str]:
        lines = []
        for msg in self.chat_memory.messages:
            role = "Кандидат" if isinstance(msg, HumanMessage) else "Интервьюер"
            lines.append(f"{role}: {msg.content}")
        return {"history": "\n".join(lines) if lines else "История окна пока пуста."}

    def to_serializable(self) -> List[Dict[str, str]]:
        pairs = []
        msgs = self.chat_memory.messages
        for i in range(0, len(msgs), 2):
            u = msgs[i].content if i < len(msgs) else ""
            a = msgs[i + 1].content if (i + 1) < len(msgs) else ""
            pairs.append({"input": u, "output": a})
        return pairs[-self.k:]


class InterviewSummaryMemory:
    """Суммаризирующая память на базе LLM."""

    def __init__(self, llm: ChatOpenAI, initial_summary: str = ""):
        self.llm = llm
        self.summary = initial_summary or "Собеседование только началось."
        self.summary_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Ты — модуль суммаризации памяти диалога. Обнови краткую сводку технического интервью (до 3 предложений), "
             "отметив темы, на которые кандидат ответил, и его текущие результаты."),
            ("human",
             "Текущая сводка:\n{current_summary}\n\n"
             "Новая реплика кандидата: {user_input}\n"
             "Ответ интервьюера: {ai_output}\n\n"
             "Обновленная краткая сводка:")
        ])
        self.chain = self.summary_prompt | self.llm | StrOutputParser()

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        user_input = str(inputs.get("input", ""))
        ai_output = str(outputs.get("output", ""))
        try:
            res = self.chain.invoke({
                "current_summary": self.summary,
                "user_input": user_input[:350],
                "ai_output": ai_output[:350],
            }).strip()
            if res:
                self.summary = res
        except Exception:
            self.summary = f"{self.summary} | Последний ответ: {user_input[:60]}..."

    def load_memory_variables(self) -> Dict[str, str]:
        return {"summary": self.summary}


class HybridFileMemory:
    """Персистентная память фактов, адаптивного уровня и слоев истории в memory_v6.json."""

    def __init__(self, filepath: str = MEMORY_FILE, llm: Optional[ChatOpenAI] = None):
        self.path = Path(filepath)
        self.data: Dict[str, Any] = self._load()
        layers = self.data.get("memory_layers", {})
        self.window_memory = InterviewBufferWindowMemory(
            k=layers.get("window_k", 2),
            initial_pairs=layers.get("window_buffer", []),
        )
        self.summary_memory = InterviewSummaryMemory(
            llm=llm,
            initial_summary=layers.get("dialogue_summary", ""),
        ) if llm else None

    def _default_data(self) -> Dict[str, Any]:
        return {
            "candidate": {
                "name": "Виктор",
                "target_role": "Python Developer",
                "current_level": "middle",
                "skills": ["Python", "SQL", "Алгоритмы", "FastAPI", "Asyncio", "RAG", "LangGraph"],
            },
            "memory_layers": {
                "window_k": 2,
                "window_buffer": [],
                "dialogue_summary": (
                    "Собеседование начинается. Кандидат Виктор претендует на позицию "
                    "Python Developer (уровень middle)."
                ),
            },
            "completed_questions": {},
            "question_bank": {
                "junior": [
                    {
                        "id": "jun_py_list_tuple",
                        "topic": "Python Core",
                        "level": "junior",
                        "question": "В чем ключевые различия между list и tuple в Python? В каких случаях кортеж может быть ключом словаря (dict), а когда нет?",
                        "hint": "Подумайте про изменяемость (mutability), хешируемость (hashable) и вложенные изменяемые элементы.",
                    },
                    {
                        "id": "jun_sql_joins",
                        "topic": "Базы данных / SQL",
                        "level": "junior",
                        "question": "Чем отличается INNER JOIN от LEFT JOIN в SQL? Приведите пример, когда в строках правой таблицы появятся NULL-значения.",
                        "hint": "Вспомните, как обрабатываются несовпадающие строки левой таблицы при LEFT JOIN.",
                    },
                ],
                "middle": [
                    {
                        "id": "mid_gil_threading",
                        "topic": "Python Core",
                        "level": "middle",
                        "question": "Как устроен GIL (Global Interpreter Lock) в CPython? В каких задачах он становится узким местом, а когда не мешает производительности?",
                        "hint": "Разделите задачи на CPU-bound и I/O-bound, вспомните про Reference Counting.",
                    },
                    {
                        "id": "mid_sql_indexes_like",
                        "topic": "Базы данных / SQL",
                        "level": "middle",
                        "question": "В чем разница между WHERE и HAVING в SQL? Почему условие LIKE '%abc' не может эффективно использовать стандартный B-Tree индекс?",
                        "hint": "WHERE фильтрует до агрегации, а B-Tree упорядочивает строки слева направо.",
                    },
                    {
                        "id": "mid_orm_n_plus_one",
                        "topic": "Архитектура и ORM",
                        "level": "middle",
                        "question": "Что такое проблема N+1 запросов при работе с ORM и какими методами (например, в Django ORM или SQLAlchemy) она решается?",
                        "hint": "Вспомните разницу между жадной загрузкой через JOIN (select_related) и отдельным запросом с WHERE IN (prefetch_related).",
                    },
                ],
                "senior": [
                    {
                        "id": "sen_asyncio_event_loop",
                        "topic": "Асинхронность / Asyncio",
                        "level": "senior",
                        "question": "Как внутри устроен Event Loop в asyncio? Что произойдет, если внутри async-корутины вызвать синхронный blocking-код (например, requests.get или time.sleep), и как правильно изолировать такие вызовы?",
                        "hint": "Подумайте про кооперативную многозадачность, системные вызовы epoll/kqueue и изоляцию через asyncio.to_thread / loop.run_in_executor.",
                    },
                    {
                        "id": "sen_distributed_saga_outbox",
                        "topic": "Highload & Микросервисы",
                        "level": "senior",
                        "question": "Как обеспечить согласованность данных между микросервисами и брокером сообщений (Kafka/RabbitMQ) без использования тяжелых 2PC-транзакций?",
                        "hint": "Вспомните паттерн Transactional Outbox (с CDC/Debezium) и паттерн Saga с компенсирующими транзакциями.",
                    },
                ],
            },
            "session_meta": {
                "last_updated": None,
                "total_turns": 0,
                "rag_enabled": True,
                "langgraph_enabled": True,
            },
        }

    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            data = self._default_data()
            self._save(data)
            return data
        try:
            with self.path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return self._default_data()

    def _save(self, data: Optional[Dict[str, Any]] = None) -> None:
        if data is not None:
            self.data = data
        if hasattr(self, "window_memory") and self.window_memory:
            self.data["memory_layers"]["window_buffer"] = self.window_memory.to_serializable()
        if hasattr(self, "summary_memory") and self.summary_memory:
            self.data["memory_layers"]["dialogue_summary"] = self.summary_memory.summary
        self.data["session_meta"]["last_updated"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def reload(self) -> None:
        self.data = self._load()

    def get_level(self) -> str:
        return self.data.get("candidate", {}).get("current_level", "middle")

    def get_candidate_name(self) -> str:
        return self.data.get("candidate", {}).get("name", "Кандидат")

    def update_interaction(self, user_input: str, ai_output: str) -> None:
        self.reload()
        self.window_memory.save_context({"input": user_input}, {"output": ai_output})
        if self.summary_memory:
            self.summary_memory.save_context({"input": user_input}, {"output": ai_output})
        self.data["session_meta"]["total_turns"] = self.data["session_meta"].get("total_turns", 0) + 1
        self._save()

    def get_context_string(self) -> str:
        self.reload()
        cand = self.data.get("candidate", {})
        completed = self.data.get("completed_questions", {})
        win = self.window_memory.load_memory_variables()["history"]
        summary = (
            self.summary_memory.load_memory_variables()["summary"]
            if self.summary_memory
            else self.data.get("memory_layers", {}).get("dialogue_summary", "")
        )
        return (
            f"Кандидат: {cand.get('name', 'Виктор')} | Текущий уровень: {cand.get('current_level', 'middle').upper()}\n"
            f"Пройдено тем: {len(completed)}\n"
            f"Сводка предыдущего контекста (SummaryMemory): {summary}\n"
            f"Последние реплики (BufferWindow k={self.window_memory.k}):\n{win}"
        )


# ===========================================================================
# 3. ИНСТРУМЕНТЫ @tool (LangChain Core + LangGraph ToolNode)
# ===========================================================================
@tool
def fetch_question_by_level(level: str = "middle") -> str:
    """Выбирает следующий непройденный вопрос из memory_v6.json под уровень кандидата."""
    path = Path(MEMORY_FILE)
    if not path.exists():
        return json.dumps({"status": "ALL_COMPLETED"})
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    completed = set(data.get("completed_questions", {}).keys())
    bank = data.get("question_bank", {})
    order = [level.lower()] + [lvl for lvl in ["middle", "senior", "junior"] if lvl != level.lower()]

    for lvl in order:
        for q in bank.get(lvl, []):
            if q["id"] not in completed:
                return json.dumps(q, ensure_ascii=False)
    return json.dumps({"status": "ALL_COMPLETED"}, ensure_ascii=False)


@tool
def check_python_syntax(code: str) -> str:
    """Проверяет синтаксис фрагмента кода Python через ast.parse."""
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
        f_str = ", ".join(dict.fromkeys(features)) if features else "базовые инструкции"
        return f"AST: синтаксис корректен ({f_str})."
    except SyntaxError as err:
        return f"AST Ошибка в строке {err.lineno}: {err.msg}"


@tool
def record_score_and_adapt_level(question_id: str, score: int, feedback: str, user_answer: str) -> str:
    """Фиксирует оценку и адаптирует уровень знаний (junior <-> middle <-> senior)."""
    path = Path(MEMORY_FILE)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    old_level = data["candidate"].get("current_level", "middle").lower()
    levels = ["junior", "middle", "senior"]
    idx = levels.index(old_level) if old_level in levels else 1

    if score >= 8 and idx < 2:
        new_level = levels[idx + 1]
    elif score <= 4 and idx > 0:
        new_level = levels[idx - 1]
    else:
        new_level = old_level

    data["candidate"]["current_level"] = new_level
    data.setdefault("completed_questions", {})[question_id] = {
        "score": score,
        "feedback": feedback,
        "user_answer": user_answer[:300],
        "level_transition": f"{old_level} -> {new_level}",
        "completed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return json.dumps({
        "question_id": question_id,
        "score": score,
        "old_level": old_level,
        "new_level": new_level,
    }, ensure_ascii=False)


# ===========================================================================
# 4. СХЕМА КЛАССИФИКАЦИИ И ПОЛЬЗОВАТЕЛЬСКИЙ ВВОД
# ===========================================================================
class CandidateInputSchema(BaseModel):
    intent: Literal["technical_answer", "consult_rag", "ask_hint", "negative_or_tired"] = Field(
        description=(
            "Класс намерения кандидата: "
            "'technical_answer' — ответ на вопрос интервью; "
            "'consult_rag' — вопрос кандидатом ('а как правильно?', 'объясни подробнее', 'в чем суть?'); "
            "'ask_hint' — просьба дать небольшую подсказку/наводку; "
            "'negative_or_tired' — усталость, раздражение, жалоба на сложность."
        )
    )
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Тональность сообщения: positive / neutral / negative"
    )
    has_code: bool = Field(description="True, если текст содержит Python-код")
    reason: str = Field(description="Краткое пояснение классификации")


def get_user_input() -> str:
    """Считывает одно- или многострочный ввод кандидата (поддержка вставки и :code)."""
    print("\n\033[1;32mКандидат > \033[0m", end="", flush=True)
    try:
        first_line = sys.stdin.readline()
    except (KeyboardInterrupt, EOFError):
        return "выход"

    if not first_line:
        return "выход"

    if first_line.strip() in [":code", ":paste", "```"]:
        print("\033[0;33m  📝 [Многострочный режим. Вставьте код и введите :send или дважды Enter]:\033[0m")
        lines = []
        empty = 0
        while True:
            try:
                line = sys.stdin.readline()
            except (KeyboardInterrupt, EOFError):
                break
            if not line or line.strip() in [":send", ":end", "```"]:
                break
            if line.strip() == "":
                empty += 1
                if empty >= 2:
                    break
            else:
                empty = 0
            lines.append(line)
        return "".join(lines).strip()

    lines = [first_line]
    while True:
        rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
        if rlist:
            next_l = sys.stdin.readline()
            if not next_l:
                break
            lines.append(next_l)
        else:
            break
    return "".join(lines).strip()


# ===========================================================================
# 5. LANGGRAPH STATE (1. Описать и создать State)
# ===========================================================================
class InterviewState(TypedDict, total=False):
    # Управление циклом и режимом работы
    mode: str                                  # "interactive" | "demo"
    demo_queue: List[Dict[str, str]]
    demo_step_index: int
    should_exit: bool

    # Текущий вопрос
    question_id: str
    question_topic: str
    question_level: str
    question_text: str

    # Ввод кандидата и классификация
    candidate_answer: str
    intent: str
    sentiment: str
    has_code: bool
    classification_reason: str

    # RAG-контекст
    expanded_query: str
    rag_context: str
    rag_sources: List[Dict[str, Any]]

    # История сообщений для LLM + ToolNode (Занятие 07, ex_08)
    messages: Annotated[list, add_messages]
    code_check_res: str

    # Результат ветки и памяти
    active_branch: str
    llm_output: str
    dialogue: str
    question_completed: bool
    score: Optional[int]
    feedback: str
    old_level: str
    new_level: str
    memory_context: str
    turn_log: List[str]


# ===========================================================================
# 6. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ УЗЛОВ ГРАФА
# ===========================================================================
def _heuristic_classify(text: str) -> CandidateInputSchema:
    """Быстрая эвристическая классификация и страховка при сбое парсера."""
    low = text.lower().strip()
    has_code = any(m in text for m in ["def ", "return ", "import ", "class ", "try:", "except"])

    consult_triggers = [
        "а как правильно", "как правильно", "объясни", "расскажи подробнее",
        "в чем суть", "не знаю, расскажи", "как это устроено", "поясни", "что такое",
    ]
    tired_triggers = ["устал", "сложно", "надоело", "бесит", "не понимаю", "тяжело"]
    hint_triggers = ["подскажи", "подсказка", "наводка", "затрудняюсь", "не помню", "hint"]

    if any(t in low for t in consult_triggers) and len(low) < 140:
        return CandidateInputSchema(
            intent="consult_rag", sentiment="neutral", has_code=has_code,
            reason="Запрос RAG-консультации.",
        )
    if any(t in low for t in tired_triggers):
        return CandidateInputSchema(
            intent="negative_or_tired", sentiment="negative", has_code=has_code,
            reason="Усталость кандидата.",
        )
    if any(t in low for t in hint_triggers) and len(low) < 100:
        return CandidateInputSchema(
            intent="ask_hint", sentiment="neutral", has_code=has_code,
            reason="Запрос подсказки.",
        )
    return CandidateInputSchema(
        intent="technical_answer",
        sentiment="positive" if len(text) > 100 else "neutral",
        has_code=has_code,
        reason="Технический ответ на вопрос.",
    )


def _render_service_cell(state: InterviewState, score: Optional[int], feedback: str, new_lvl: str) -> None:
    """Отрисовывает изолированный сервисный блок (CELL) отдельно от реплики интервьюера."""
    border = "─" * 74
    expanded_q = state.get("expanded_query", "")
    rag_sources = state.get("rag_sources", [])
    code_res = state.get("code_check_res", "")
    old_lvl = state.get("old_level", "middle")

    score_text = f"{score}/10" if score is not None else "Без оценки (консультация / подсказка)"
    lvl_text = f"{old_lvl.upper()} -> {new_lvl.upper()}" if old_lvl != new_lvl else f"{new_lvl.upper()}"

    print(f"\n\033[1;34m┌{border}┐\033[0m")
    print(f"\033[1;34m│  🔍 [СЕРВИСНАЯ CELL: LANGGRAPH · RAG · TOOLNODE · QUERY EXPANSION]{' ' * 5}│\033[0m")
    print(f"\033[1;34m├{border}┤\033[0m")
    print(f"\033[0;34m│  • Вопрос / Тема:       \033[1;37m{state.get('question_topic')} ({state.get('question_id')})\033[0m")
    print(
        f"\033[0;34m│  • Классификатор:       \033[1;36mintent={state.get('intent')} | "
        f"sentiment={state.get('sentiment')} | has_code={state.get('has_code')}\033[0m"
    )
    print(f"\033[0;34m│  • Query Expansion:     \033[0;33m{expanded_q[:66]}...\033[0m")

    print(f"\033[0;34m│  • Извлечено из RAG:    \033[1;32m{len(rag_sources)} документов из ChromaDB\033[0m")
    for i, src in enumerate(rag_sources, 1):
        print(f"\033[0;34m│     [{i}] similarity={src['similarity']:.3f} | {src['title'][:50]}\033[0m")

    if code_res:
        print(f"\033[0;34m│  • ToolNode (AST код):  \033[0;37m{code_res[:65]}\033[0m")

    print(f"\033[0;34m│  • Узел ветки LangGraph:\033[1;35m {state.get('active_branch')}\033[0m")
    print(f"\033[0;34m│  • Оценка / Вердикт:    \033[1;33m{score_text}\033[0m ({feedback[:40]})")
    print(f"\033[0;34m│  • Уровень кандидата:   \033[1;33m{lvl_text}\033[0m")
    print(f"\033[0;34m│  • Память:              \033[0;37m{MEMORY_FILE} + InMemorySaver (Window k=2 + Summary)\033[0m")
    print(f"\033[1;34m└{border}┘\033[0m\n")


def _build_branch_prompts() -> Dict[str, Tuple[str, ChatPromptTemplate]]:
    """Возвращает промпты для всех 6 специализированных узлов ответа."""
    return {
        "rag_consult_node": (
            "rag_consultation_node",
            ChatPromptTemplate.from_messages([
                ("system",
                 "Ты — Senior Tech Lead и наставник на собеседовании.\n"
                 "Кандидат попросил объяснить правильное решение или рассказать детали по теме.\n"
                 "Отвечай СТРОГО на основе предоставленного контекста базы знаний (RAG Context). "
                 "Не используй непроверенные домыслы. Если в контексте ответа нет — скажи: "
                 "«В базе знаний нет данных по этому нюансу».\n\n"
                 "ЭТАЛОННЫЕ ЗНАНИЯ ИЗ БАЗЫ (RAG Context):\n{rag_context}\n\n"
                 "ПРАВИЛА ОТВЕТА:\n"
                 "1. Первой строкой напиши: РЕЖИМ: RAG_CONSULTATION\n"
                 "2. Понятно, структурированно и профессионально объясни суть технологии кандидату."),
                ("human", "Вопрос: {question_text}\nЗапрос кандидата: {candidate_answer}"),
            ]),
        ),
        "empathy_support_node": (
            "empathy_support_node",
            ChatPromptTemplate.from_messages([
                ("system",
                 "Ты — понимающий Tech Lead. Кандидат устал или переживает из-за сложности.\n"
                 "Контекст памяти: {memory_context}\n"
                 "База знаний (RAG): {rag_context}\n\n"
                 "Первой строкой напиши: РЕЖИМ: EMPATHY_SUPPORT\n"
                 "Поддержи кандидата и дай краткую наводку из базы знаний, чтобы помочь собраться с мыслями."),
                ("human", "Вопрос: {question_text}\nРеплика кандидата: {candidate_answer}"),
            ]),
        ),
        "rag_hint_node": (
            "rag_hint_node",
            ChatPromptTemplate.from_messages([
                ("system",
                 "Ты — интервьюер. Кандидат попросил наводящую подсказку.\n"
                 "Используй эталонный контекст из базы знаний (RAG Context), чтобы дать краткую, "
                 "направляющую мысль, НЕ раскрывая полный ответ целиком:\n{rag_context}\n\n"
                 "Первой строкой напиши: РЕЖИМ: HINT_PROVIDED\n"
                 "Сформулируй дружелюбную наводку и предложи кандидату попробовать ответить."),
                ("human", "Вопрос: {question_text}\nЗапрос кандидата: {candidate_answer}"),
            ]),
        ),
        "eval_senior_node": (
            "senior_rag_eval_node",
            ChatPromptTemplate.from_messages([
                ("system",
                 "Ты — Principal Architect. Уровень кандидата: SENIOR.\n"
                 "Оцени ответ кандидата СТРОГО на основе эталонного контекста из базы знаний (RAG Ground Truth).\n"
                 "Проверь знание внутренних механизмов, компромиссов производительности и точность формулировок.\n\n"
                 "ЭТАЛОН ИЗ БАЗЫ ЗНАНИЙ (RAG):\n{rag_context}\n\n"
                 "Результат анализа кода (ToolNode): {code_check_res}\n\n"
                 "ФОРМАТ ОТВЕТА (первые 2 строки строго):\n"
                 "ОЦЕНКА: <число от 1 до 10>\n"
                 "ФИДБЕК: <краткое резюме до 15 слов, что верно, а что из эталона упущено>\n"
                 "Затем дай глубокий комментарий со ссылкой на критерии из базы знаний."),
                ("human", "Вопрос: {question_text}\nОтвет кандидата:\n{candidate_answer}"),
            ]),
        ),
        "eval_junior_node": (
            "junior_rag_eval_node",
            ChatPromptTemplate.from_messages([
                ("system",
                 "Ты — доброжелательный ментор. Уровень кандидата: JUNIOR.\n"
                 "Сверь ответ с эталонной базой знаний (RAG Context). Отмечай правильные базовые мысли и мягко разъясняй ошибки.\n\n"
                 "ЭТАЛОН ИЗ БАЗЫ ЗНАНИЙ (RAG):\n{rag_context}\n\n"
                 "Результат анализа кода (ToolNode): {code_check_res}\n\n"
                 "ФОРМАТ ОТВЕТА (первые 2 строки строго):\n"
                 "ОЦЕНКА: <число от 1 до 10>\n"
                 "ФИДБЕК: <краткое резюме>\n"
                 "Затем ободряющий комментарий."),
                ("human", "Вопрос: {question_text}\nОтвет кандидата:\n{candidate_answer}"),
            ]),
        ),
        "eval_middle_node": (
            "middle_rag_eval_node",
            ChatPromptTemplate.from_messages([
                ("system",
                 "Ты — Senior Tech Lead. Уровень кандидата: MIDDLE.\n"
                 "Сверь ответ кандидата с эталонными знаниями из базы (RAG Ground Truth).\n"
                 "Отметь, насколько полно раскрыты ключевые механизмы из эталона.\n\n"
                 "ЭТАЛОН ИЗ БАЗЫ ЗНАНИЙ (RAG):\n{rag_context}\n\n"
                 "Результат анализа кода (ToolNode): {code_check_res}\n\n"
                 "ФОРМАТ ОТВЕТА (первые 2 строки строго):\n"
                 "ОЦЕНКА: <число от 1 до 10>\n"
                 "ФИДБЕК: <краткое резюме до 15 слов>\n"
                 "Затем конструктивный разбор ответа со ссылкой на критерии базы знаний."),
                ("human", "Вопрос: {question_text}\nОтвет кандидата:\n{candidate_answer}"),
            ]),
        ),
    }


def _make_response_node(
    branch_name: str,
    prompt: ChatPromptTemplate,
    llm: ChatOpenAI,
) -> Callable[[InterviewState], Dict[str, Any]]:
    """Фабрика узлов генерации ответа (исключает дублирование логики вызова LLM)."""
    chain = prompt | llm | StrOutputParser()

    def _node(state: InterviewState) -> Dict[str, Any]:
        try:
            output = chain.invoke({
                "rag_context": state.get("rag_context", ""),
                "memory_context": state.get("memory_context", ""),
                "code_check_res": state.get("code_check_res") or "Код не передан.",
                "question_text": state.get("question_text", ""),
                "candidate_answer": state.get("candidate_answer", ""),
            })
            return {"active_branch": branch_name, "llm_output": output}
        except Exception as exc:
            err_msg = (
                f"РЕЖИМ: EMPATHY_SUPPORT\n"
                f"[Ошибка обращения к локальному LLM ({exc}). "
                f"Проверьте, что llama-server запущен на порту 8080.]"
            )
            return {
                "active_branch": branch_name,
                "llm_output": err_msg,
                "should_exit": True,
            }

    return _node


# ===========================================================================
# 7. СБОРКА ГРАФА LANGGRAPH (Nodes → Edges → Compile)
# ===========================================================================
def build_interview_graph(
    llm: ChatOpenAI,
    rag_retriever: Optional[TechnicalRAGRetriever],
    memory: Optional[HybridFileMemory],
):
    """
    Собирает и компилирует циклический StateGraph собеседования с ToolNode и InMemorySaver.
    При передаче rag_retriever=None, memory=None граф компилируется в облегченном режиме (для --graph).
    """
    cls_parser = PydanticOutputParser(pydantic_object=CandidateInputSchema)
    classifier_prompt = PromptTemplate(
        template=(
            "Определи намерение кандидата (intent), тональность (sentiment) и наличие кода (has_code).\n\n"
            "Вопрос: {question_text}\n"
            "Ответ: {candidate_answer}\n\n"
            "{format_instruction}"
        ),
        input_variables=["question_text", "candidate_answer"],
        partial_variables={"format_instruction": cls_parser.get_format_instructions()},
    )
    expand_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Ты — ассистент поисковой системы по базе знаний для Python-разработчиков. "
         "Переформулируй вопрос интервьюера и реплику кандидата в эффективный поисковый запрос: "
         "добавь ключевые технические термины, синонимы и понятия (например, 'CPython GIL Reference Counting', "
         "'B-Tree Index Range Scan WHERE HAVING', 'asyncio Event Loop epoll to_thread', 'Transactional Outbox Saga CDC'). "
         "Верни ТОЛЬКО переформулированную поисковую строку без кавычек и пояснений."),
        ("human", "Вопрос интервью: {question_text}\nРеплика кандидата: {candidate_answer}"),
    ])
    expand_chain = expand_prompt | llm | StrOutputParser()

    # ---------- УЗЛЫ ГРАФА (2. Nodes) ----------
    def select_question(state: InterviewState) -> Dict[str, Any]:
        mode = state.get("mode", "interactive")
        if mode == "demo":
            queue = state.get("demo_queue", [])
            idx = state.get("demo_step_index", 0)
            if idx >= len(queue):
                return {"should_exit": True}
            step = queue[idx]
            curr_lvl = memory.get_level() if memory else "middle"
            mem_ctx = memory.get_context_string() if memory else ""
            return {
                "should_exit": False,
                "question_id": step["q_id"],
                "question_topic": step["q_topic"],
                "question_level": curr_lvl,
                "question_text": step["q_text"],
                "question_completed": False,
                "old_level": curr_lvl,
                "memory_context": mem_ctx,
            }

        curr_lvl = memory.get_level() if memory else "middle"
        q_raw = fetch_question_by_level.invoke({"level": curr_lvl})
        q_data = json.loads(q_raw)
        if q_data.get("status") == "ALL_COMPLETED":
            return {"should_exit": True}

        mem_ctx = memory.get_context_string() if memory else ""
        return {
            "should_exit": False,
            "question_id": q_data["id"],
            "question_topic": q_data["topic"],
            "question_level": q_data["level"],
            "question_text": q_data["question"],
            "question_completed": False,
            "old_level": curr_lvl,
            "memory_context": mem_ctx,
        }

    def ask_candidate(state: InterviewState) -> Dict[str, Any]:
        mode = state.get("mode", "interactive")
        q_topic = state.get("question_topic", "")
        q_lvl = state.get("question_level", "middle").upper()
        q_text = state.get("question_text", "")

        if mode == "demo":
            queue = state.get("demo_queue", [])
            idx = state.get("demo_step_index", 0)
            step = queue[idx]
            print(f"\033[1;33m>>> {step['desc']}\033[0m")
            print(f"\033[1;37m❓ [Тема: {q_topic} | Уровень: {q_lvl}]:\033[0m {q_text}")
            print(f"\033[1;32mКандидат >\033[0m {step['answer']}")
            return {
                "candidate_answer": step["answer"],
                "demo_step_index": idx + 1,
                "should_exit": False,
            }

        print(f"\033[1;37m❓ [Уровень: {q_lvl} | Тема: {q_topic}]:\033[0m {q_text}")
        while True:
            answer = get_user_input()
            if answer:
                break

        if answer.lower() in {"выход", "exit", "quit", "завершить"}:
            return {"should_exit": True}
        return {"candidate_answer": answer, "should_exit": False}

    def classify_input(state: InterviewState) -> Dict[str, Any]:
        q_text = state.get("question_text", "")
        answer = state.get("candidate_answer", "")

        print("\n\033[0;33m[LangGraph: Классификация -> ToolNode(AST) -> Query Expansion -> RAG...]\033[0m")
        heur = _heuristic_classify(answer)
        if heur.intent in ("consult_rag", "ask_hint", "negative_or_tired"):
            cls_obj = heur
        else:
            try:
                raw_cls = (classifier_prompt | llm | StrOutputParser()).invoke({
                    "question_text": q_text,
                    "candidate_answer": answer,
                })
                cls_obj = cls_parser.parse(raw_cls)
                if heur.has_code:
                    cls_obj.has_code = True
            except Exception:
                cls_obj = heur

        turn_idx = len(state.get("turn_log", []))
        human_msg = HumanMessage(content=answer)
        if cls_obj.has_code:
            # Формируем tool_calls в AIMessage, чтобы граф направил поток в стандартный ToolNode
            ai_msg = AIMessage(
                content="",
                tool_calls=[{
                    "name": "check_python_syntax",
                    "args": {"code": answer},
                    "id": f"call_ast_{turn_idx}",
                }],
            )
        else:
            ai_msg = AIMessage(content="no_tool_needed")

        return {
            "intent": cls_obj.intent,
            "sentiment": cls_obj.sentiment,
            "has_code": cls_obj.has_code,
            "classification_reason": cls_obj.reason,
            "code_check_res": "",
            "messages": [human_msg, ai_msg],
        }

    tools_node = ToolNode([check_python_syntax])

    def query_expansion(state: InterviewState) -> Dict[str, Any]:
        code_res = state.get("code_check_res", "")
        msgs = state.get("messages", [])
        if state.get("has_code") and msgs and isinstance(msgs[-1], ToolMessage):
            code_res = str(msgs[-1].content)

        q_text = state.get("question_text", "")
        answer = state.get("candidate_answer", "")
        try:
            expanded = expand_chain.invoke({
                "question_text": q_text,
                "candidate_answer": answer,
            }).strip().replace('"', "").replace("'", "")
        except Exception:
            expanded = f"{q_text} {answer[:80]}"

        return {"expanded_query": expanded, "code_check_res": code_res}

    def rag_retrieve(state: InterviewState) -> Dict[str, Any]:
        if rag_retriever is None:
            return {"rag_context": "", "rag_sources": []}
        scored_docs = rag_retriever.retrieve(state.get("expanded_query", ""), top_k=2)
        rag_context = rag_retriever.format_context(scored_docs)
        rag_sources = [
            {"title": doc.metadata.get("title", f"Док #{i}"), "similarity": float(sc)}
            for i, (doc, sc) in enumerate(scored_docs, 1)
        ]
        return {"rag_context": rag_context, "rag_sources": rag_sources}

    def update_memory_and_render(state: InterviewState) -> Dict[str, Any]:
        raw = state.get("llm_output", "")
        branch = state.get("active_branch", "middle_rag_eval_node")
        q_id = state.get("question_id", "")
        user_ans = state.get("candidate_answer", "")
        old_lvl = state.get("old_level", "middle")
        new_lvl = old_lvl

        if branch in ("rag_consultation_node", "empathy_support_node", "rag_hint_node"):
            dialogue = re.sub(r"РЕЖИМ:\s*[A-Z_]+\s*", "", raw).strip()
            question_completed = False
            score: Optional[int] = None
            feedback = (
                "RAG-Консультация по эталонной базе знаний"
                if branch == "rag_consultation_node"
                else "Поддержка кандидата / Подсказка из RAG"
            )
        else:
            question_completed = True
            sc_match = re.search(r"ОЦЕНКА:\s*(\d+)", raw, re.IGNORECASE)
            score = max(1, min(10, int(sc_match.group(1)))) if sc_match else 8

            fb_match = re.search(r"ФИДБЕК:\s*([^\n\r]+)", raw, re.IGNORECASE)
            feedback = fb_match.group(1).strip() if fb_match else "Ответ оценен на основе RAG-эталона."

            dialogue = re.sub(r"ОЦЕНКА:\s*\d+", "", raw, flags=re.IGNORECASE)
            dialogue = re.sub(r"ФИДБЕК:\s*[^\n\r]+", "", dialogue, flags=re.IGNORECASE).strip()

            res_raw = record_score_and_adapt_level.invoke({
                "question_id": q_id,
                "score": score,
                "feedback": feedback,
                "user_answer": user_ans,
            })
            try:
                new_lvl = json.loads(res_raw).get("new_level", old_lvl)
            except Exception:
                pass

        if memory is not None:
            memory.update_interaction(user_input=user_ans, ai_output=dialogue)

        _render_service_cell(state, score, feedback, new_lvl)
        print(f"\033[1;36mИнтервьюер >\033[0m {dialogue}\n")
        if state.get("mode") == "demo":
            print("─" * 76)

        log_entry = f"[{branch}] {q_id}: score={score if score is not None else '-'}, level={new_lvl}"
        turn_log = (state.get("turn_log", []) + [log_entry])[-10:]

        return {
            "dialogue": dialogue,
            "question_completed": question_completed,
            "score": score,
            "feedback": feedback,
            "new_level": new_lvl,
            "turn_log": turn_log,
        }

    def finish_interview(state: InterviewState) -> Dict[str, Any]:
        curr_lvl = memory.get_level().upper() if memory else state.get("new_level", "middle").upper()
        summary_text = (
            memory.summary_memory.summary
            if memory and memory.summary_memory
            else "Сводка сохранена в файле памяти."
        )
        print("\n" + "=" * 76)
        if state.get("mode") == "demo":
            print("  ✅ ДЕМОНСТРАЦИЯ LANGGRAPH + RAG ЗАВЕРШЕНА!")
        else:
            print("  🏁 СЕССИЯ СОБЕСЕДОВАНИЯ LANGGRAPH ЗАВЕРШЕНА!")
        print(f"  Файл памяти:           {MEMORY_FILE}")
        print(f"  Итоговый уровень:      {curr_lvl}")
        print(f"  Сводка SummaryMemory:  {summary_text}")
        if state.get("turn_log"):
            print("  Журнал шагов графа:")
            for item in state["turn_log"]:
                print(f"    - {item}")
        print("=" * 76)
        return {}

    # ---------- МАРШРУТИЗАТОРЫ (Routers для условных рёбер) ----------
    def route_after_select(state: InterviewState) -> str:
        return "finish" if state.get("should_exit") else "ask"

    def route_after_ask(state: InterviewState) -> str:
        return "finish" if state.get("should_exit") else "classify"

    def route_after_classify(state: InterviewState) -> str:
        last_msg = state["messages"][-1]
        return "tools" if getattr(last_msg, "tool_calls", None) else "expand"

    def route_by_intent_and_level(state: InterviewState) -> str:
        intent = state.get("intent", "technical_answer")
        sentiment = state.get("sentiment", "neutral")
        level = state.get("old_level", "middle")

        if intent == "consult_rag":
            return "consult"
        if intent == "negative_or_tired" or sentiment == "negative":
            return "empathy"
        if intent == "ask_hint":
            return "hint"
        if level == "senior":
            return "senior"
        if level == "junior":
            return "junior"
        return "middle"

    def route_next_turn(state: InterviewState) -> str:
        if state.get("should_exit"):
            return "finish"
        if state.get("mode") == "demo":
            queue = state.get("demo_queue", [])
            if state.get("demo_step_index", 0) >= len(queue):
                return "finish"
            return "next_question"
        if state.get("question_completed"):
            return "next_question"
        return "retry_same"

    # ---------- РЕГИСТРАЦИЯ УЗЛОВ ----------
    graph = StateGraph(InterviewState)
    graph.add_node("select_question", select_question)
    graph.add_node("ask_candidate", ask_candidate)
    graph.add_node("classify_input", classify_input)
    graph.add_node("tools", tools_node)
    graph.add_node("query_expansion", query_expansion)
    graph.add_node("rag_retrieve", rag_retrieve)

    branch_prompts = _build_branch_prompts()
    for node_name, (branch_label, prompt_tpl) in branch_prompts.items():
        graph.add_node(node_name, _make_response_node(branch_label, prompt_tpl, llm))

    graph.add_node("update_memory_and_render", update_memory_and_render)
    graph.add_node("finish_interview", finish_interview)

    # ---------- ПОСТРОЕНИЕ РЁБЕР (3. Edges) ----------
    graph.add_edge(START, "select_question")

    graph.add_conditional_edges(
        "select_question",
        route_after_select,
        {"ask": "ask_candidate", "finish": "finish_interview"},
    )
    graph.add_conditional_edges(
        "ask_candidate",
        route_after_ask,
        {"classify": "classify_input", "finish": "finish_interview"},
    )
    graph.add_conditional_edges(
        "classify_input",
        route_after_classify,
        {"tools": "tools", "expand": "query_expansion"},
    )
    graph.add_edge("tools", "query_expansion")
    graph.add_edge("query_expansion", "rag_retrieve")

    graph.add_conditional_edges(
        "rag_retrieve",
        route_by_intent_and_level,
        {
            "consult": "rag_consult_node",
            "empathy": "empathy_support_node",
            "hint": "rag_hint_node",
            "senior": "eval_senior_node",
            "junior": "eval_junior_node",
            "middle": "eval_middle_node",
        },
    )

    for node_name in branch_prompts:
        graph.add_edge(node_name, "update_memory_and_render")

    graph.add_conditional_edges(
        "update_memory_and_render",
        route_next_turn,
        {
            "next_question": "select_question",
            "retry_same": "ask_candidate",
            "finish": "finish_interview",
        },
    )
    graph.add_edge("finish_interview", END)

    # ---------- КОМПИЛЯЦИЯ С CHECKPOINTER (4. Compile) ----------
    return graph.compile(checkpointer=InMemorySaver())


# ===========================================================================
# 8. ВИЗУАЛИЗАЦИЯ ГРАФА (--graph), ДЕМО (--demo) И ТОЧКА ВХОДА
# ===========================================================================
def show_graph_diagram(app) -> None:
    """Печатает ASCII и Mermaid-схему графа LangGraph и пробует сохранить PNG."""
    print("=== LANGGRAPH ASCII ===")
    try:
        app.get_graph().print_ascii()
    except Exception as exc:
        print(f"[ASCII недоступен (возможно, не установлен grandalf): {exc}]")

    print("\n=== LANGGRAPH MERMAID ===")
    print(app.get_graph().draw_mermaid())

    try:
        png_bytes = app.get_graph().draw_mermaid_png()
        with open(GRAPH_PNG_FILE, "wb") as f:
            f.write(png_bytes)
        print(f"\n[PNG схема графа сохранена в {GRAPH_PNG_FILE}]")
    except Exception as exc:
        print(f"\n[PNG не сгенерирован (требуется доступ к mermaid.ink API): {exc}]")


def get_demo_queue() -> List[Dict[str, str]]:
    """Три демонстрационных шага: RAG-консультация -> Код через ToolNode -> Senior Asyncio."""
    return [
        {
            "desc": "ШАГ 1: Запрос RAG-консультации («А как правильно? Объясни подробно»)",
            "q_id": "mid_sql_indexes_like",
            "q_topic": "Базы данных / SQL",
            "q_text": (
                "В чем разница между WHERE и HAVING в SQL? Почему условие LIKE '%abc' "
                "не может эффективно использовать стандартный B-Tree индекс?"
            ),
            "answer": (
                "Не уверен в деталях, а как правильно? Объясни подробно разницу между "
                "WHERE и HAVING, и почему B-Tree индекс ломается на проценте?"
            ),
        },
        {
            "desc": "ШАГ 2: Ответ с Python-кодом (ToolNode AST + RAG-эталон GIL + рост уровня middle -> senior)",
            "q_id": "mid_gil_threading",
            "q_topic": "Python Core",
            "q_text": (
                "Как устроен GIL (Global Interpreter Lock) в CPython? В каких задачах "
                "он становится узким местом, а когда не мешает производительности?"
            ),
            "answer": (
                "GIL в CPython — это глобальный мьютекс для защиты подсчета ссылок (Reference Counting). "
                "В CPU-bound задачах он становится узким местом, поэтому используют multiprocessing "
                "или C-расширения. В I/O-bound задачах поток отпускает GIL при ожидании сети/диска.\n"
                "def calculate_cpu(n: int) -> int:\n"
                "    try:\n"
                "        return sum(i * i for i in range(n))\n"
                "    except Exception:\n"
                "        return 0"
            ),
        },
        {
            "desc": "ШАГ 3: Ответ на Senior-вопрос по Asyncio (сверка с RAG-эталоном Event Loop)",
            "q_id": "sen_asyncio_event_loop",
            "q_topic": "Асинхронность / Asyncio",
            "q_text": (
                "Как внутри устроен Event Loop в asyncio? Что произойдет, если внутри "
                "async-корутины вызвать синхронный blocking-код (requests.get или time.sleep), "
                "и как правильно изолировать такие вызовы?"
            ),
            "answer": (
                "Event Loop крутится в одном потоке на epoll или kqueue. Если вызвать requests.get, "
                "весь поток зависнет, и другие корутины остановятся. Чтобы этого избежать, "
                "можно вынести вызов в asyncio.to_thread."
            ),
        },
    ]


def main() -> None:
    base_url = os.getenv("LLAMA_API_BASE", "http://127.0.0.1:8080/v1")
    llm = ChatOpenAI(
        model="local-model",
        base_url=base_url,
        api_key="not-needed",
        temperature=0.1,
    )

    # Быстрый режим вывода схемы графа без загрузки SentenceTransformers и ChromaDB
    if "--graph" in sys.argv:
        app = build_interview_graph(llm=llm, rag_retriever=None, memory=None)
        show_graph_diagram(app)
        return

    print("=" * 76)
    print("  AI Mock Interviewer v6.0 (LangGraph StateGraph + RAG + ToolNode)")
    print(f"  Векторная база RAG: {CHROMA_DIR} (ChromaDB + SentenceTransformers)")
    print(f"  Файл памяти:        {MEMORY_FILE} + InMemorySaver (Window k=2 + Summary)")
    print("  Команды:            'выход', 'exit' | Справка RAG: 'а как правильно?'")
    print("  Опции запуска:      --demo | --graph")
    print("=" * 76)

    rag_retriever = TechnicalRAGRetriever()
    memory = HybridFileMemory(filepath=MEMORY_FILE, llm=llm)
    app = build_interview_graph(llm=llm, rag_retriever=rag_retriever, memory=memory)

    config = {
        "configurable": {"thread_id": "interview-v6"},
        "recursion_limit": 100,
    }

    if "--demo" in sys.argv:
        print("\n\033[1;35m=== ЗАПУСК ДЕМОНСТРАЦИОННОГО СЦЕНАРИЯ ДЗ №6 (LANGGRAPH + RAG) ===\033[0m\n")
        initial_state: InterviewState = {
            "mode": "demo",
            "demo_queue": get_demo_queue(),
            "demo_step_index": 0,
            "should_exit": False,
            "messages": [],
            "turn_log": [],
        }
        app.invoke(initial_state, config=config)
        return

    cand_name = memory.get_candidate_name()
    curr_lvl = memory.get_level().upper()
    print(f"\n\033[1;36mИнтервьюер >\033[0m Приветствую, {cand_name}!")
    print(f"  Текущий адаптивный уровень: \033[1;33m{curr_lvl}\033[0m.")
    print("  Граф LangGraph, ChromaDB RAG и ToolNode инициализированы. Начинаем!\n")

    initial_state = {
        "mode": "interactive",
        "should_exit": False,
        "messages": [],
        "turn_log": [],
    }
    app.invoke(initial_state, config=config)


if __name__ == "__main__":
    main()
