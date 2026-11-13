#!/usr/bin/env python3
"""
AI Mock Interviewer v5.0 (RAG in the Question-Answer Loop)
Лабораторная работа №5 (Занятие 06) по курсу «LLM-агенты: от первого запроса до HARNESS».

Ключевые механизмы:
1. Векторная база знаний (ChromaDB + SentenceTransformers Embeddings):
   - Коллекция эталонных технических материалов (knowledge_base.json) в ./chroma_db.
   - Класс LocalSTEmbeddings (наследник langchain_core.embeddings.Embeddings).
   - Стандартный LangChain Retriever (as_retriever, k=2) и косинусное ранжирование.
2. Расширение поискового запроса (Query Expansion из 02_xbase_exp_rag_lf.py):
   - Шаг expand_query: LLM обогащает запрос кандидата терминами, синонимами и концепциями CPython/SQL/Highload.
3. Двусторонний RAG в цикле вопросов и ответов:
   - Направление 1 (RAG-Evaluator): сопоставление ответа кандидата с эталонным контекстом базы знаний
     для объективной оценки без галлюцинаций.
   - Направление 2 (RAG-Consultant): ответы на вопросы «а как правильно?», «объясни тему» строго по документам базы.
4. Интеграция с многоуровневой памятью и ветвлением RunnableBranch:
   - WindowBufferMemory (k=2) + SummaryMemory (LLM-сжатие) + FileFactMemory (memory_v5.json).
   - Адаптивный уровень знаний: junior <-> middle <-> senior.
   - CustomServiceOutputCell: изолированный сервисный вывод с отображением RAG-контекста и метрик.
"""

import os
import sys
import ast
import json
import re
import select
import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

# LangChain Core & OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)

# ChromaDB & Vector Store
try:
    import chromadb
    from langchain_chroma import Chroma
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

from sentence_transformers import SentenceTransformer

MEMORY_FILE = "memory_v5.json"
KB_FILE = "knowledge_base.json"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "interview_knowledge_base"


# 1. EMBEDDINGS & РЕТРИВЕР RAG
class LocalSTEmbeddings(Embeddings):
    """
    Класс эмбеддингов на базе SentenceTransformer ('all-MiniLM-L6-v2'),
    реализующий контракт LangChain Embeddings: embed_documents и embed_query.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], normalize_embeddings=True).tolist()[0]


class TechnicalRAGRetriever:
    """
    Модуль управления базой знаний RAG.
    Инициализирует постоянное векторное хранилище (ChromaDB) или легковесный
    fallback-ретривер на numpy, наполняет его документами из knowledge_base.json
    и предоставляет метод поиска top_k релевантных фрагментов с оценкой сходства.
    """

    def __init__(self, kb_path: str = KB_FILE, persist_dir: str = CHROMA_DIR):
        self.kb_path = Path(kb_path)
        self.persist_dir = persist_dir
        self.embeddings = LocalSTEmbeddings("all-MiniLM-L6-v2")
        self.vectorstore = None
        self._init_vectorstore()

    def _load_kb_documents(self) -> List[Document]:
        if not self.kb_path.exists():
            return []
        with self.kb_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        docs = []
        for item in data:
            # Формируем богатый текст документа: Заголовок + Контент + Критерии оценки
            rubric = item.get("evaluation_rubric", {})
            rubric_str = (
                f"\nКритерии эталонного ответа: Отлично: {rubric.get('excellent', '')}. "
                f"Допустимо: {rubric.get('acceptable', '')}. "
                f"Слабо: {rubric.get('poor', '')}"
            ) if rubric else ""

            full_text = f"ТЕМА: {item.get('topic')}\nДОКУМЕНТ: {item.get('title')}\n\n{item.get('content')}{rubric_str}"
            metadata = {
                "id": item.get("id"),
                "topic": item.get("topic"),
                "title": item.get("title"),
                "tags": ", ".join(item.get("tags", []))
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
            # Проверяем количество документов в коллекции, при необходимости наполняем
            coll = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            if coll.count() == 0 and raw_docs:
                self.vectorstore.add_documents(raw_docs)
        else:
            # Fallback на прямое индексирование документов в памяти
            self.raw_docs = raw_docs
            self.doc_embeddings = self.embeddings.embed_documents([d.page_content for d in raw_docs])

    def retrieve(self, query: str, top_k: int = 2) -> List[Tuple[Document, float]]:
        """Извлекает top_k документов и косинусную схожесть (similarity score)."""
        if self.vectorstore is not None:
            results = self.vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
            return results
        else:
            # Ручной расчет косинусного сходства через скалярное произведение нормализованных векторов
            import numpy as np
            q_emb = np.array(self.embeddings.embed_query(query))
            scores = [float(np.dot(q_emb, np.array(d_emb))) for d_emb in self.doc_embeddings]
            indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
            return [(self.raw_docs[i], score) for i, score in indexed]

    def format_context(self, scored_docs: List[Tuple[Document, float]]) -> str:
        """Склеивает найденные документы в единый блок контекста для LLM."""
        if not scored_docs:
            return "В базе знаний нет релевантных материалов по данному вопросу."
        parts = []
        for i, (doc, score) in enumerate(scored_docs, 1):
            title = doc.metadata.get("title", f"Документ {i}")
            topic = doc.metadata.get("topic", "Общее")
            parts.append(f"[{i}] {title} (Сходство: {score:.3f} | Раздел: {topic}):\n{doc.page_content}")
        return "\n\n" + ("\n" + "─" * 40 + "\n").join(parts)


# 2. МНОГОУРОВНЕВАЯ ПАМЯТЬ (Window Buffer + Summary + File Facts)
class InterviewBufferWindowMemory:
    """Оконная память: последние k обменов репликами."""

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

    def load_memory_variables(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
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
    """Суммаризирующая память (ConversationSummaryMemory на базе LLM)."""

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

    def load_memory_variables(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        return {"summary": self.summary}


class HybridFileMemory(Runnable):
    """
    Персистентная память фактов, адаптивного уровня и состояний диалога в memory_v5.json.
    """

    def __init__(self, filepath: str = MEMORY_FILE, llm: Optional[ChatOpenAI] = None):
        self.path = Path(filepath)
        self.data: Dict[str, Any] = self._load()
        layers = self.data.get("memory_layers", {})
        self.window_memory = InterviewBufferWindowMemory(
            k=layers.get("window_k", 2),
            initial_pairs=layers.get("window_buffer", [])
        )
        self.summary_memory = InterviewSummaryMemory(
            llm=llm,
            initial_summary=layers.get("dialogue_summary", "")
        ) if llm else None

    def _default_data(self) -> Dict[str, Any]:
        return {
            "candidate": {
                "name": "Виктор",
                "target_role": "Python Developer",
                "current_level": "middle",
                "skills": ["Python", "SQL", "Алгоритмы", "FastAPI", "Asyncio", "RAG"]
            },
            "memory_layers": {
                "window_k": 2,
                "window_buffer": [],
                "dialogue_summary": "Собеседование начинается. Кандидат Виктор претендует на позицию Python Developer (middle)."
            },
            "completed_questions": {},
            "question_bank": {
                "junior": [
                    {
                        "id": "jun_py_list_tuple",
                        "topic": "Python Core",
                        "level": "junior",
                        "question": "В чем ключевые различия между list и tuple в Python? В каких случаях кортеж может быть ключом словаря (dict), а когда нет?",
                        "hint": "Подумайте про изменяемость (mutability), хешируемость (hashable) и вложенные изменяемые элементы."
                    },
                    {
                        "id": "jun_sql_joins",
                        "topic": "Базы данных / SQL",
                        "level": "junior",
                        "question": "Чем отличается INNER JOIN от LEFT JOIN в SQL? Приведите пример, когда в строках правой таблицы появятся NULL-значения.",
                        "hint": "Вспомните, как обрабатываются несовпадающие строки левой таблицы при LEFT JOIN."
                    }
                ],
                "middle": [
                    {
                        "id": "mid_gil_threading",
                        "topic": "Python Core",
                        "level": "middle",
                        "question": "Как устроен GIL (Global Interpreter Lock) в CPython? В каких задачах он становится узким местом, а когда не мешает производительности?",
                        "hint": "Разделите задачи на CPU-bound и I/O-bound, вспомните про Reference Counting."
                    },
                    {
                        "id": "mid_sql_indexes_like",
                        "topic": "Базы данных / SQL",
                        "level": "middle",
                        "question": "В чем разница между WHERE и HAVING в SQL? Почему условие LIKE '%abc' не может эффективно использовать стандартный B-Tree индекс?",
                        "hint": "WHERE фильтрует до агрегации, а B-Tree упорядочивает строки слева направо."
                    },
                    {
                        "id": "mid_orm_n_plus_one",
                        "topic": "Архитектура и ORM",
                        "level": "middle",
                        "question": "Что такое проблема N+1 запросов при работе с ORM и какими методами (например, в Django ORM или SQLAlchemy) она решается?",
                        "hint": "Вспомните разницу между жадной загрузкой через JOIN (select_related) и отдельным запросом с WHERE IN (prefetch_related)."
                    }
                ],
                "senior": [
                    {
                        "id": "sen_asyncio_event_loop",
                        "topic": "Асинхронность / Asyncio",
                        "level": "senior",
                        "question": "Как внутри устроен Event Loop в asyncio? Что произойдет, если внутри async-корутины вызвать синхронный blocking-код (например, requests.get или time.sleep), и как правильно изолировать такие вызовы?",
                        "hint": "Подумайте про кооперативную многозадачность, системные вызовы epoll/kqueue и изоляцию через asyncio.to_thread / loop.run_in_executor."
                    },
                    {
                        "id": "sen_distributed_saga_outbox",
                        "topic": "Highload & Микросервисы",
                        "level": "senior",
                        "question": "Как обеспечить согласованность данных между микросервисами и брокером сообщений (Kafka/RabbitMQ) без использования тяжелых 2PC-транзакций?",
                        "hint": "Вспомните паттерн Transactional Outbox (с CDC/Debezium) и паттерн Saga с компенсирующими транзакциями."
                    }
                ]
            },
            "session_meta": {
                "last_updated": None,
                "total_turns": 0,
                "rag_enabled": True
            }
        }

    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            d = self._default_data()
            self._save(d)
            return d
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

    def invoke(self, input: Any = None, config=None, **kwargs) -> str:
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


@tool
def fetch_question_by_level(level: str = "middle") -> str:
    """Выбирает следующий непройденный вопрос из memory_v5.json под уровень кандидата."""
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
        "completed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return json.dumps({
        "question_id": question_id,
        "score": score,
        "old_level": old_level,
        "new_level": new_level
    }, ensure_ascii=False)


# 3. СХЕМА КЛАССИФИКАЦИИ И РАЗБОР ВХОДНЫХ ПАРАМЕТРОВ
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


class RAGParameterInspectorCell(Runnable):
    """
    Кастомный компонент конвейера:
    1. Классифицирует намерение кандидата.
    2. Выполняет Query Expansion через LLM
    3. Извлекает эталонные документы из векторной базы знаний RAG.
    4. При наличии кода запускает @tool check_python_syntax.
    """

    def __init__(self, llm: ChatOpenAI, rag_retriever: TechnicalRAGRetriever, memory: HybridFileMemory):
        self.llm = llm
        self.retriever = rag_retriever
        self.memory = memory
        self.parser = PydanticOutputParser(pydantic_object=CandidateInputSchema)

        # Промпт расширения запроса
        self.expand_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Ты — ассистент поисковой системы по базе знаний для Python-разработчиков. "
             "Переформулируй вопрос интервьюера и реплику кандидата в эффективный поисковый запрос: "
             "добавь ключевые технические термины, синонимы и понятия (например, 'CPython GIL Reference Counting', "
             "'B-Tree Index Range Scan WHERE HAVING', 'asyncio Event Loop epoll to_thread', 'Transactional Outbox Saga CDC'). "
             "Верни ТОЛЬКО переформулированную поисковую строку без кавычек и пояснений."),
            ("human", "Вопрос интервью: {question_text}\nРеплика кандидата: {candidate_answer}")
        ])
        self.expand_chain = self.expand_prompt | self.llm | StrOutputParser()

        # Промпт классификации реплики
        self.classifier_prompt = PromptTemplate(
            template=(
                "Определи намерение кандидата (intent), тональность (sentiment) и наличие кода (has_code).\n\n"
                "Вопрос: {question_text}\n"
                "Ответ: {candidate_answer}\n\n"
                "{format_instruction}"
            ),
            input_variables=["question_text", "candidate_answer"],
            partial_variables={"format_instruction": self.parser.get_format_instructions()},
        )

    def _heuristic_classify(self, text: str) -> CandidateInputSchema:
        low = text.lower().strip()
        has_code = any(m in text for m in ["def ", "return ", "import ", "class ", "try:", "except"])

        consult_triggers = [
            "а как правильно", "как правильно", "объясни", "расскажи подробнее",
            "в чем суть", "не знаю, расскажи", "как это устроено", "поясни", "что такое"
        ]
        tired_triggers = ["устал", "сложно", "надоело", "бесит", "не понимаю", "тяжело"]
        hint_triggers = ["подскажи", "подсказка", "наводка", "затрудняюсь", "не помню", "hint"]

        if any(t in low for t in consult_triggers) and len(low) < 140:
            return CandidateInputSchema(intent="consult_rag", sentiment="neutral", has_code=has_code, reason="Запрос RAG-консультации.")
        if any(t in low for t in tired_triggers):
            return CandidateInputSchema(intent="negative_or_tired", sentiment="negative", has_code=has_code, reason="Усталость кандидата.")
        if any(t in low for t in hint_triggers) and len(low) < 100:
            return CandidateInputSchema(intent="ask_hint", sentiment="neutral", has_code=has_code, reason="Запрос подсказки.")
        return CandidateInputSchema(
            intent="technical_answer",
            sentiment="positive" if len(text) > 100 else "neutral",
            has_code=has_code,
            reason="Технический ответ на вопрос."
        )

    def invoke(self, inputs: Dict[str, Any], config=None, **kwargs) -> Dict[str, Any]:
        q_text = inputs["question_text"]
        user_answer = inputs["candidate_answer"]

        # 1. Классификация
        heur = self._heuristic_classify(user_answer)
        if heur.intent in ("consult_rag", "ask_hint", "negative_or_tired"):
            cls_obj = heur
        else:
            try:
                raw_cls = (self.classifier_prompt | self.llm | StrOutputParser()).invoke({
                    "question_text": q_text,
                    "candidate_answer": user_answer
                })
                cls_obj = self.parser.parse(raw_cls)
                if heur.has_code:
                    cls_obj.has_code = True
            except Exception:
                cls_obj = heur

        # 2. (Расширение запроса)
        try:
            expanded_query = self.expand_chain.invoke({
                "question_text": q_text,
                "candidate_answer": user_answer
            }).strip()
            # Очистка от лишних кавычек
            expanded_query = expanded_query.replace('"', '').replace("'", "")
        except Exception:
            expanded_query = f"{q_text} {user_answer[:80]}"

        # 3. RAG Retrieval по расширенному запросу
        scored_docs = self.retriever.retrieve(expanded_query, top_k=2)
        rag_context = self.retriever.format_context(scored_docs)

        # 4. Проверка кода через @tool при наличии
        code_check_res = ""
        if cls_obj.has_code:
            code_check_res = check_python_syntax.invoke({"code": user_answer})

        # 5. Контекст памяти
        memory_ctx = self.memory.invoke()
        curr_lvl = self.memory.get_level()

        return {
            **inputs,
            "classification": cls_obj,
            "intent": cls_obj.intent,
            "sentiment": cls_obj.sentiment,
            "has_code": cls_obj.has_code,
            "expanded_query": expanded_query,
            "scored_docs": scored_docs,
            "rag_context": rag_context,
            "code_check_res": code_check_res,
            "memory_context": memory_ctx,
            "current_level": curr_lvl,
        }


# 4. УСЛОВНЫЙ КОНВЕЙЕР С RAG И СЕРВИСНАЯ ЯЧЕЙКА ВЫВОДА
def build_rag_pipeline(llm: ChatOpenAI, rag_retriever: TechnicalRAGRetriever, memory: HybridFileMemory) -> Runnable:
    inspector = RAGParameterInspectorCell(llm=llm, rag_retriever=rag_retriever, memory=memory)

    # Ветка 1: RAG-Консультация («А как правильно?») — строгий ответ по контексту базы знаний
    consult_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Ты — Senior Tech Lead и наставник на собеседовании.\n"
         "Кандидат попросил объяснить правильное решение или рассказать детали по теме.\n"
         "Отвечай СТРОГО на основе предоставленного контекста базы знаний (RAG Context). "
         "Не используй непроверенные домыслы. Если в контексте ответа нет — скажи: «В базе знаний нет данных по этому нюансу».\n\n"
         "ЭТАЛОННЫЕ ЗНАНИЯ ИЗ БАЗЫ (RAG Context):\n{rag_context}\n\n"
         "ПРАВИЛА ОТВЕТА:\n"
         "1. Первой строкой напиши: РЕЖИМ: RAG_CONSULTATION\n"
         "2. Понятно, структурированно и профессионально объясни суть технологии кандидату."),
        ("human", "Вопрос: {question_text}\nЗапрос кандидата: {candidate_answer}")
    ])

    # Ветка 2: Эмпатия / Усталость кандидата
    empathy_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Ты — понимающий Tech Lead. Кандидат устал или переживает из-за сложности.\n"
         "Контекст памяти: {memory_context}\n"
         "База знаний (RAG): {rag_context}\n\n"
         "Первой строкой напиши: РЕЖИМ: EMPATHY_SUPPORT\n"
         "Поддержи кандидата и дай краткую наводку из базы знаний, чтобы помочь собраться с мыслями."),
        ("human", "Вопрос: {question_text}\nРеплика кандидата: {candidate_answer}")
    ])

    # Ветка 3: Подсказка по теме из базы знаний
    hint_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Ты — интервьюер. Кандидат попросил наводящую подсказку.\n"
         "Используй эталонный контекст из базы знаний (RAG Context), чтобы дать краткую, "
         "направляющую мысль, НЕ раскрывая полный ответ целиком:\n{rag_context}\n\n"
         "Первой строкой напиши: РЕЖИМ: HINT_PROVIDED\n"
         "Сформулируй дружелюбную наводку и предложи кандидату попробовать ответить."),
        ("human", "Вопрос: {question_text}\nЗапрос кандидата: {candidate_answer}")
    ])

    # Ветка 4: RAG-Оценка уровня SENIOR (строгая проверка против эталона)
    senior_eval_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Ты — Principal Architect. Уровень кандидата: SENIOR.\n"
         "Оцени ответ кандидата СТРОГО на основе эталонного контекста из базы знаний (RAG Ground Truth).\n"
         "Проверь знание внутренних механизмов, компромиссов производительности и точность формулировок.\n\n"
         "ЭТАЛОН ИЗ БАЗЫ ЗНАНИЙ (RAG):\n{rag_context}\n\n"
         "Результат анализа кода: {code_check_res}\n\n"
         "ФОРМАТ ОТВЕТА (первые 2 строки строго):\n"
         "ОЦЕНКА: <число от 1 до 10>\n"
         "ФИДБЕК: <краткое резюме до 15 слов, что верно, а что из эталона упущено>\n"
         "Затем дай глубокий комментарий со ссылкой на критерии из базы знаний."),
        ("human", "Вопрос: {question_text}\nОтвет кандидата:\n{candidate_answer}")
    ])

    # Ветка 5: RAG-Оценка уровня JUNIOR
    junior_eval_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Ты — доброжелательный ментор. Уровень кандидата: JUNIOR.\n"
         "Сверь ответ с эталонной базой знаний (RAG Context). Отмечай правильные базовые мысли и мягко разъясняй ошибки.\n\n"
         "ЭТАЛОН ИЗ БАЗЫ ЗНАНИЙ (RAG):\n{rag_context}\n\n"
         "ФОРМАТ ОТВЕТА (первые 2 строки строго):\n"
         "ОЦЕНКА: <число от 1 до 10>\n"
         "ФИДБЕК: <краткое резюме>\n"
         "Затем ободряющий комментарий."),
        ("human", "Вопрос: {question_text}\nОтвет кандидата:\n{candidate_answer}")
    ])

    # Ветка 6 (Default): RAG-Оценка уровня MIDDLE
    middle_eval_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Ты — Senior Tech Lead. Уровень кандидата: MIDDLE.\n"
         "Сверь ответ кандидата с эталонными знаниями из базы (RAG Ground Truth).\n"
         "Отметь, насколько полно раскрыты ключевые механизмы из эталона.\n\n"
         "ЭТАЛОН ИЗ БАЗЫ ЗНАНИЙ (RAG):\n{rag_context}\n\n"
         "Результат анализа кода: {code_check_res}\n\n"
         "ФОРМАТ ОТВЕТА (первые 2 строки строго):\n"
         "ОЦЕНКА: <число от 1 до 10>\n"
         "ФИДБЕК: <краткое резюме до 15 слов>\n"
         "Затем конструктивный разбор ответа со ссылкой на критерии базы знаний."),
        ("human", "Вопрос: {question_text}\nОтвет кандидата:\n{candidate_answer}")
    ])

    # Условный роутер RunnableBranch
    branch_router = RunnableBranch(
        (
            lambda x: x["intent"] == "consult_rag",
            RunnablePassthrough.assign(
                active_branch=lambda _: "rag_consultation_branch",
                llm_output=consult_prompt | llm | StrOutputParser()
            )
        ),
        (
            lambda x: x["intent"] == "negative_or_tired" or x["sentiment"] == "negative",
            RunnablePassthrough.assign(
                active_branch=lambda _: "empathy_support_branch",
                llm_output=empathy_prompt | llm | StrOutputParser()
            )
        ),
        (
            lambda x: x["intent"] == "ask_hint",
            RunnablePassthrough.assign(
                active_branch=lambda _: "rag_hint_branch",
                llm_output=hint_prompt | llm | StrOutputParser()
            )
        ),
        (
            lambda x: x["current_level"] == "senior",
            RunnablePassthrough.assign(
                active_branch=lambda _: "senior_rag_eval_branch",
                llm_output=senior_eval_prompt | llm | StrOutputParser()
            )
        ),
        (
            lambda x: x["current_level"] == "junior",
            RunnablePassthrough.assign(
                active_branch=lambda _: "junior_rag_eval_branch",
                llm_output=junior_eval_prompt | llm | StrOutputParser()
            )
        ),
        # Default — Middle
        RunnablePassthrough.assign(
            active_branch=lambda _: "middle_rag_eval_branch",
            llm_output=middle_eval_prompt | llm | StrOutputParser()
        )
    )

    return inspector | branch_router | CustomServiceOutputCell(memory=memory)


class CustomServiceOutputCell(Runnable):
    """
    Сервисная ячейка:
    - Парсит оценку / фидбек из ответа модели.
    - Вызывает @tool record_score_and_adapt_level для синхронизации с memory_v5.json.
    - Отрисовывает структурированный сервисный блок с метриками RAG, Query Expansion и памяти.
    """

    def __init__(self, memory: HybridFileMemory):
        self.memory = memory

    def invoke(self, state: Dict[str, Any], config=None, **kwargs) -> Dict[str, Any]:
        raw = state.get("llm_output", "")
        branch = state.get("active_branch", "middle_rag_eval_branch")
        q_id = state["question_id"]
        user_ans = state["candidate_answer"]

        question_completed = False
        score = None
        feedback = ""
        old_lvl = state.get("current_level", "middle")
        new_lvl = old_lvl

        if branch in ("rag_consultation_branch", "empathy_support_branch", "rag_hint_branch"):
            dialogue = re.sub(r"РЕЖИМ:\s*[A-Z_]+\s*", "", raw).strip()
            feedback = (
                "RAG-Консультация по эталонной базе знаний"
                if branch == "rag_consultation_branch"
                else "Поддержка кандидата / Подсказка из RAG"
            )
        else:
            question_completed = True
            sc_match = re.search(r"ОЦЕНКА:\s*(\d+)", raw, re.IGNORECASE)
            score = int(sc_match.group(1)) if sc_match else 8
            score = max(1, min(10, score))

            fb_match = re.search(r"ФИДБЕК:\s*([^\n\r]+)", raw, re.IGNORECASE)
            feedback = fb_match.group(1).strip() if fb_match else "Ответ оценен на основе RAG-эталона."

            dialogue = re.sub(r"ОЦЕНКА:\s*\d+", "", raw, flags=re.IGNORECASE)
            dialogue = re.sub(r"ФИДБЕК:\s*[^\n\r]+", "", dialogue, flags=re.IGNORECASE).strip()

            # Сохранение оценки и адаптация уровня в памяти
            res_raw = record_score_and_adapt_level.invoke({
                "question_id": q_id,
                "score": score,
                "feedback": feedback,
                "user_answer": user_ans
            })
            try:
                res = json.loads(res_raw)
                new_lvl = res.get("new_level", old_lvl)
            except Exception:
                pass

        # Обновление оконной и суммаризирующей памяти
        self.memory.update_interaction(user_input=user_ans, ai_output=dialogue)

        # Вывод сервисного блока
        self.render_cell(state, branch, score, feedback, old_lvl, new_lvl)

        return {
            "dialogue": dialogue,
            "question_completed": question_completed,
            "score": score,
            "branch": branch,
            "new_level": new_lvl,
        }

    def render_cell(self, state: Dict[str, Any], branch: str, score: Optional[int], feedback: str, old_lvl: str, new_lvl: str):
        border = "─" * 74
        cls_obj: CandidateInputSchema = state["classification"]
        expanded_q = state.get("expanded_query", "")
        scored_docs = state.get("scored_docs", [])
        code_res = state.get("code_check_res", "")

        score_text = f"{score}/10" if score is not None else "Без оценки (консультация / подсказка)"
        lvl_text = f"{old_lvl.upper()} -> {new_lvl.upper()}" if old_lvl != new_lvl else f"{new_lvl.upper()}"

        print(f"\n\033[1;34m┌{border}┐\033[0m")
        print(f"\033[1;34m│  🔍 [СЕРВИСНАЯ CELL: RAG-КОНТЕКСТ · QUERY EXPANSION · ВЕТВЛЕНИЕ]{' ' * 9}│\033[0m")
        print(f"\033[1;34m├{border}┤\033[0m")
        print(f"\033[0;34m│  • Вопрос / Тема:        \033[1;37m{state.get('question_topic')} ({state['question_id']})\033[0m")
        print(f"\033[0;34m│  • Классификатор:        \033[1;36mintent={cls_obj.intent} | sentiment={cls_obj.sentiment}\033[0m")
        print(f"\033[0;34m│  • Query Expansion (LLM):\033[0;33m {expanded_q[:68]}...\033[0m")

        print(f"\033[0;34m│  • Извлечено из RAG:     \033[1;32m{len(scored_docs)} документов из ChromaDB\033[0m")
        for i, (doc, sc) in enumerate(scored_docs, 1):
            title = doc.metadata.get("title", f"Док #{i}")
            print(f"\033[0;34m│     [{i}] similarity={sc:.3f} | {title[:50]}\033[0m")

        if code_res:
            print(f"\033[0;34m│  • AST Проверка кода:    \033[0;37m{code_res[:65]}\033[0m")

        print(f"\033[0;34m│  • Ветка RunnableBranch: \033[1;35m{branch}\033[0m")
        print(f"\033[0;34m│  • Оценка / Вердикт:     \033[1;33m{score_text}\033[0m ({feedback[:42]})")
        print(f"\033[0;34m│  • Уровень кандидата:    \033[1;33m{lvl_text}\033[0m")
        print(f"\033[0;34m│  • Память:               \033[0;37m{MEMORY_FILE} синхронизирован (Window k=2 + Summary)\033[0m")
        print(f"\033[1;34m└{border}┘\033[0m\n")


# 5. ВВОД ПОЛЬЗОВАТЕЛЯ И ДЕМОНСТРАЦИОННЫЙ СЦЕНАРИЙ
def get_user_input() -> str:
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


def run_demo_scenario(pipeline: Runnable, memory: HybridFileMemory) -> None:
    """
    Демонстрационный прогон Лабораторной работы №5 (RAG в цикле вопросов-ответов):
    1. Кандидат запрашивает RAG-консультацию: «А как правильно? Объясни разницу WHERE vs HAVING и B-Tree».
       -> Срабатывает Query Expansion, извлекается документ SQL, агент выдает точный ответ по базе.
    2. Кандидат дает ответ на вопрос про GIL с примером кода Python.
       -> Query Expansion, извлечение эталона GIL, проверка AST-синтаксиса кода, модель сверяет ответ
          с эталоном и ставит 9/10, уровень повышается: middle -> senior.
    3. На Senior-вопросе по Asyncio кандидат отвечает частично.
       -> RAG извлекает эталон Event Loop, модель находит упущенные детали (to_thread vs run_in_executor)
          и аргументированно снижает балл, опираясь на критерии эталона.
    """
    print("\n\033[1;35m=== ЗАПУСК ДЕМОНСТРАЦИОННОГО СЦЕНАРИЯ ДЗ №5 (RAG В ЦИКЛЕ ВОПРОСОВ-ОТВЕТОВ) ===\033[0m\n")

    steps = [
        {
            "desc": "ШАГ 1: Запрос RAG-консультации («А как правильно? Расскажи подробнее»)",
            "q_id": "mid_sql_indexes_like",
            "q_topic": "Базы данных / SQL",
            "q_text": "В чем разница между WHERE и HAVING в SQL? Почему условие LIKE '%abc' не может эффективно использовать стандартный B-Tree индекс?",
            "answer": "Не уверен в деталях, а как правильно? Объясни подробно разницу между WHERE и HAVING, и почему B-Tree индекс ломается на проценте?"
        },
        {
            "desc": "ШАГ 2: Ответ кандидата с кодом Python по теме GIL (Проверка против RAG-эталона + AST-анализ + Рост уровня)",
            "q_id": "mid_gil_threading",
            "q_topic": "Python Core",
            "q_text": "Как устроен GIL (Global Interpreter Lock) в CPython? В каких задачах он становится узким местом, а когда не мешает производительности?",
            "answer": (
                "GIL в CPython — это глобальный мьютекс для защиты подсчета ссылок (Reference Counting). "
                "В CPU-bound задачах он становится узким местом, поэтому для параллельных вычислений используют multiprocessing "
                "или C-расширения с Py_BEGIN_ALLOW_THREADS. В I/O-bound задачах поток отпускает GIL во время ожидания сети или диска.\n"
                "def calculate_cpu(n: int):\n"
                "    try:\n"
                "        return sum(i * i for i in range(n))\n"
                "    except Exception:\n"
                "        return 0"
            )
        },
        {
            "desc": "ШАГ 3: Ответ на Senior-вопрос по Asyncio (Сверка с RAG-эталоном Event Loop и объективная аргументация)",
            "q_id": "sen_asyncio_event_loop",
            "q_topic": "Асинхронность / Asyncio",
            "q_text": "Как внутри устроен Event Loop в asyncio? Что произойдет, если внутри async-корутины вызвать синхронный blocking-код (requests.get или time.sleep), и как правильно изолировать такие вызовы?",
            "answer": (
                "Event Loop крутится в одном потоке на epoll или kqueue. Если вызвать requests.get, "
                "весь поток зависнет, и другие корутины остановятся. Чтобы этого избежать, можно вынести вызов в asyncio.to_thread."
            )
        }
    ]

    for step in steps:
        print(f"\033[1;33m>>> {step['desc']}\033[0m")
        print(f"\033[1;37m❓ [Тема: {step['q_topic']}]:\033[0m {step['q_text']}")
        print(f"\033[1;32mКандидат >\033[0m {step['answer']}")

        res = pipeline.invoke({
            "question_id": step["q_id"],
            "question_topic": step["q_topic"],
            "question_text": step["q_text"],
            "candidate_answer": step["answer"]
        })
        print(f"\033[1;36mИнтервьюер >\033[0m {res['dialogue']}\n")
        print("─" * 76)


def main():
    print("=" * 76)
    print("  AI Mock Interviewer v5.0 (RAG in the Question-Answer Loop)")
    print(f"  Векторная база RAG: {CHROMA_DIR} (ChromaDB + SentenceTransformers)")
    print(f"  Файл памяти:        {MEMORY_FILE} (Адаптивный уровень, окно k=2, сводка)")
    print("  Команды:            'выход', 'exit' | Режим консультации: 'а как правильно?'")
    print("  Авто-демонстрация:  python3 interview_agent_v5.py --demo")
    print("=" * 76)

    base_url = os.getenv("LLAMA_API_BASE", "http://127.0.0.1:8080/v1")
    llm = ChatOpenAI(
        model="local-model",
        base_url=base_url,
        api_key="not-needed",
        temperature=0.1
    )

    rag_retriever = TechnicalRAGRetriever()
    memory = HybridFileMemory(filepath=MEMORY_FILE, llm=llm)
    pipeline = build_rag_pipeline(llm=llm, rag_retriever=rag_retriever, memory=memory)

    if "--demo" in sys.argv:
        run_demo_scenario(pipeline, memory)
        return

    cand_name = memory.get_candidate_name()
    curr_lvl = memory.get_level().upper()
    print(f"\n\033[1;36mИнтервьюер >\033[0m Приветствую, {cand_name}!")
    print(f"  Текущий адаптивный уровень: \033[1;33m{curr_lvl}\033[0m. База знаний RAG подключена к диалогу.")
    print("  Вы можете отвечать на вопросы, просить подсказки или спрашивать: «А как правильно?» для справки.\n")

    current_q: Optional[Dict[str, Any]] = None

    while True:
        if current_q is None:
            lvl = memory.get_level()
            q_raw = fetch_question_by_level.invoke({"level": lvl})
            q_data = json.loads(q_raw)
            if q_data.get("status") == "ALL_COMPLETED":
                print("\n" + "=" * 76)
                print("  🎉 ВСЕ ВОПРОСЫ БАНКА УСПЕШНО ПРОЙДЕНЫ!")
                print(f"  Итоговый уровень: {memory.get_level().upper()}")
                print("=" * 76)
                break
            current_q = q_data

        print(
            f"\033[1;37m❓ [Уровень: {current_q['level'].upper()} | "
            f"Тема: {current_q['topic']}]:\033[0m {current_q['question']}"
        )

        user_answer = get_user_input()
        if not user_answer:
            continue

        if user_answer.lower() in ["выход", "exit", "quit", "завершить"]:
            print(f"\n\033[1;33m[Сессия сохранена в {MEMORY_FILE}. До встречи!]\033[0m")
            break

        try:
            print("\n\033[0;33m[Query Expansion -> Поиск в ChromaDB -> RAG-анализ через LangChain...]\033[0m")
            res = pipeline.invoke({
                "question_id": current_q["id"],
                "question_topic": current_q["topic"],
                "question_text": current_q["question"],
                "candidate_answer": user_answer
            })
        except Exception as e:
            print(f"\033[1;31m[Ошибка цепочки]: {e}\033[0m")
            print("Убедитесь, что llama-server запущен на порту 8080.")
            break

        print(f"\033[1;36mИнтервьюер >\033[0m {res['dialogue']}\n")

        # Если вопрос был оценен — берем следующий.
        # Если была RAG-консультация или подсказка — оставляем вопрос для ответа.
        if res["question_completed"]:
            current_q = None


if __name__ == "__main__":
    main()
