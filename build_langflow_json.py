#!/usr/bin/env python3
"""
Генератор потока LangFlow 1.14.1 для AI Mock Interviewer (ЛР №7).
Использует официальный реестр компонентов (lfx/_assets/component_index.json),
благодаря чему все узлы и хэши на 100% валидны для импорта в установленный LangFlow.

Реализованные зоны потока:
1. Knowledge (RAG): File (knowledge_docs/interview_knowledge_base.txt) -> SplitText -> Knowledge (Ingest)
   и ChatInput -> Knowledge (Retrieve) -> ParserComponent (rag_context).
2. Memory с LLM-предобработкой:
   - ChatInput -> Prompt (извлечение факта) -> LanguageModelComponent -> Memory (Store, session='candidate_facts')
   - Memory (Retrieve) + MemoryBase (candidate_interview_memory) -> ParserComponent (memory_facts).
3. If-Else (ConditionalRouter):
   - ChatInput -> Prompt (классификатор CONSULT vs EVAL) -> LanguageModelComponent -> ConditionalRouter
   - True (CONSULT): Prompt (строго по RAG и памяти) -> LanguageModelComponent -> ChatOutput (Консультация)
   - False (EVAL): Prompt -> Agent (подключен к FastMCP-серверу через MCPTools) -> ChatOutput (Оценка + MCP)
4. Batch Run (BatchLLM):
   - File (batch_answers.json) -> TypeConverter (DataFrame) -> BatchRunComponent -> ParserComponent -> ChatOutput.
"""

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import lfx

BASE_DIR = Path(__file__).resolve().parent
COMPONENT_INDEX_PATH = Path(lfx.__file__).resolve().parent / "_assets" / "component_index.json"
OUTPUT_FLOW_PATH = BASE_DIR / "langflow_interview_agent.json"

LOCAL_MODEL_SELECTION = [
    {
        "name": "local-model",
        "provider": "OpenAI",
        "metadata": {
            "model_class": "ChatOpenAI",
            "model_param": "model",
        },
    }
]


def _load_component_catalog() -> Dict[str, Dict[str, Any]]:
    with COMPONENT_INDEX_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return dict(data["entries"])


def _escape_handle_str(payload: Dict[str, Any]) -> str:
    """Формирует строковый handle в формате ReactFlow/LangFlow (с заменой '"' на 'œ')."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return raw.replace('"', "œ")


def _make_prompt_var_field(var_name: str) -> Dict[str, Any]:
    return {
        "advanced": False,
        "display_name": var_name,
        "dynamic": False,
        "field_type": "str",
        "fileTypes": [],
        "file_path": "",
        "info": "",
        "input_types": ["Message"],
        "list": False,
        "load_from_db": False,
        "multiline": True,
        "name": var_name,
        "placeholder": "",
        "required": False,
        "show": True,
        "title_case": False,
        "type": "str",
        "value": "",
    }


def make_node(
    catalog: Dict[str, Dict[str, Any]],
    category: str,
    comp_name: str,
    node_id: str,
    display_name: str,
    x: float,
    y: float,
    field_updates: Optional[Dict[str, Any]] = None,
    show_updates: Optional[Dict[str, bool]] = None,
    advanced_updates: Optional[Dict[str, bool]] = None,
    prompt_vars: Optional[List[str]] = None,
    outputs_override: Optional[List[Dict[str, Any]]] = None,
    tool_mode: Optional[bool] = None,
) -> Dict[str, Any]:
    """Создает узел графа LangFlow на основе эталонного шаблона component_index.json."""
    comp_def = copy.deepcopy(catalog[category][comp_name])
    comp_def["display_name"] = display_name

    template = comp_def.get("template", {})
    if field_updates:
        for key, val in field_updates.items():
            if key in template:
                template[key]["value"] = val

    if show_updates:
        for key, vis in show_updates.items():
            if key in template:
                template[key]["show"] = vis

    if advanced_updates:
        for key, adv in advanced_updates.items():
            if key in template:
                template[key]["advanced"] = adv

    if prompt_vars:
        field_order = comp_def.get("field_order", [])
        for var in prompt_vars:
            if var not in template:
                template[var] = _make_prompt_var_field(var)
            if var not in field_order:
                field_order.append(var)
        comp_def["field_order"] = field_order

    if outputs_override is not None:
        comp_def["outputs"] = outputs_override

    if tool_mode is not None:
        comp_def["tool_mode"] = tool_mode

    return {
        "data": {
            "id": node_id,
            "node": comp_def,
            "showNode": True,
            "type": comp_name,
        },
        "dragging": False,
        "id": node_id,
        "measured": {"height": 340, "width": 320},
        "position": {"x": x, "y": y},
        "selected": False,
        "type": "genericNode",
    }


def make_edge(
    src_node: Dict[str, Any],
    src_output_name: str,
    dst_node: Dict[str, Any],
    dst_field_name: str,
) -> Dict[str, Any]:
    """Создает валидное ребро ReactFlow между двумя узлами LangFlow."""
    src_id = src_node["id"]
    src_type = src_node["data"]["type"]
    src_outputs = src_node["data"]["node"].get("outputs", [])
    out_obj = next((o for o in src_outputs if o["name"] == src_output_name), src_outputs[0])
    out_types = out_obj.get("types") or ["Message"]

    dst_id = dst_node["id"]
    dst_template = dst_node["data"]["node"].get("template", {})
    dst_field = dst_template.get(dst_field_name, {})
    in_types = dst_field.get("input_types")
    if in_types is None:
        in_types = ["Message"]
    field_type = dst_field.get("type", "str")

    source_handle = {
        "dataType": src_type,
        "id": src_id,
        "name": src_output_name,
        "output_types": out_types,
    }
    target_handle = {
        "fieldName": dst_field_name,
        "id": dst_id,
        "inputTypes": in_types,
        "type": field_type,
    }

    sh_str = _escape_handle_str(source_handle)
    th_str = _escape_handle_str(target_handle)
    edge_id = f"xy-edge__{src_id}{sh_str}-{dst_id}{th_str}"

    return {
        "animated": False,
        "className": "",
        "data": {
            "sourceHandle": source_handle,
            "targetHandle": target_handle,
        },
        "id": edge_id,
        "selected": False,
        "source": src_id,
        "sourceHandle": sh_str,
        "target": dst_id,
        "targetHandle": th_str,
    }


def build_flow() -> Dict[str, Any]:
    catalog = _load_component_catalog()

    kb_file_path = str(BASE_DIR / "knowledge_docs" / "interview_knowledge_base.txt")
    batch_file_path = str(BASE_DIR / "batch_answers.csv")

    # =========================================================================
    # ВХОД И БАЗА ЗНАНИЙ (ZONE 1: Knowledge RAG)
    # =========================================================================
    n_chat_in = make_node(
        catalog, "input_output", "ChatInput",
        "ChatInput-interview", "Ввод кандидата (Chat Input)",
        x=0, y=500,
    )

    n_kb_file = make_node(
        catalog, "files_and_knowledge", "File",
        "File-kb-docs", "База знаний (interview_knowledge_base.txt)",
        x=0, y=0,
        field_updates={"path": [kb_file_path]},
    )

    n_split = make_node(
        catalog, "processing", "SplitText",
        "SplitText-kb", "Разбиение базы на чанки (Split Text)",
        x=420, y=0,
        field_updates={"chunk_size": 800, "chunk_overlap": 100},
    )

    n_kb_ingest = make_node(
        catalog, "files_and_knowledge", "Knowledge",
        "Knowledge-ingest", "Knowledge (Загрузка RAG)",
        x=840, y=0,
        field_updates={
            "mode": "Ingest",
            "knowledge_base": "",
            "chunk_size": 800,
        },
        outputs_override=[
            {
                "allows_loop": False,
                "cache": True,
                "display_name": "Results",
                "group_outputs": False,
                "method": "build_kb_info",
                "name": "dataframe_output",
                "selected": "JSON",
                "types": ["JSON"],
            }
        ],
    )

    n_kb_retrieve = make_node(
        catalog, "files_and_knowledge", "Knowledge",
        "Knowledge-retrieve", "Knowledge (Поиск RAG)",
        x=420, y=320,
        field_updates={
            "mode": "Retrieve",
            "knowledge_base": "",
            "top_k": 2,
            "include_metadata": True,
        },
        show_updates={
            "input_df": False,
            "column_config": False,
            "chunk_size": False,
            "api_key": False,
            "allow_duplicates": False,
            "metadata_json": False,
            "search_query": True,
            "top_k": True,
            "include_metadata": True,
            "include_embeddings": True,
            "metadata_filter": True,
        },
        outputs_override=[
            {
                "allows_loop": False,
                "cache": True,
                "display_name": "Results",
                "group_outputs": False,
                "method": "retrieve_data",
                "name": "retrieve_data",
                "selected": "Table",
                "types": ["Table"],
            }
        ],
    )

    n_rag_parser = make_node(
        catalog, "processing", "ParserComponent",
        "Parser-rag", "Парсер RAG-контекста",
        x=840, y=320,
        field_updates={"mode": "Parser", "pattern": "{content}", "sep": "\n---\n"},
    )

    # =========================================================================
    # ПАМЯТЬ С LLM-ПРЕДОБРАБОТКОЙ (ZONE 2: Fact Extraction + Memory + MemoryBase)
    # =========================================================================
    n_fact_prompt = make_node(
        catalog, "models_and_agents", "Prompt Template",
        "Prompt-fact-extractor", "Промпт извлечения фактов (LLM Preproc)",
        x=420, y=720,
        field_updates={
            "template": (
                "Проанализируй сообщение кандидата и извлеки ОДИН краткий технический факт "
                "(стек, уровень, сильная сторона или пробел) одной строкой на русском.\n"
                "Сообщение кандидата: {candidate_message}"
            )
        },
        prompt_vars=["candidate_message"],
    )

    n_fact_llm = make_node(
        catalog, "models_and_agents", "LanguageModelComponent",
        "LanguageModel-fact", "LLM Предобработка фактов (llama-server)",
        x=840, y=720,
        field_updates={
            "model": LOCAL_MODEL_SELECTION,
            "provider": "OpenAI",
            "model_name": "local-model",
            "api_key": "",
            "temperature": 0.0,
            "system_message": "Извлекай только краткие факты о технических навыках кандидата.",
        },
    )

    n_mem_store = make_node(
        catalog, "models_and_agents", "Memory",
        "Memory-store-facts", "Memory Store (Сохранение фактов)",
        x=1260, y=720,
        field_updates={
            "mode": "Store",
            "session_id": "candidate_facts",
            "sender": "Machine",
            "sender_name": "FactExtractor",
        },
        show_updates={
            "message": True,
            "sender": True,
            "sender_name": True,
            "n_messages": False,
            "order": False,
            "template": False,
        },
        outputs_override=[
            {
                "allows_loop": False,
                "cache": True,
                "display_name": "Stored Messages",
                "dynamic": True,
                "hidden": True,
                "method": "store_message",
                "name": "stored_messages",
                "selected": "Message",
                "types": ["Message"],
            }
        ],
    )

    n_mem_retrieve = make_node(
        catalog, "models_and_agents", "Memory",
        "Memory-retrieve-facts", "Memory Retrieve (Факты и история)",
        x=420, y=1040,
        field_updates={
            "mode": "Retrieve",
            "session_id": "candidate_facts",
            "n_messages": 6,
            "order": "Ascending",
            "sender_type": "Machine and User",
            "template": "{sender_name}: {text}",
        },
    )

    n_memory_base = make_node(
        catalog, "files_and_knowledge", "MemoryBase",
        "MemoryBase-longterm", "Memory Base (Векторная память фактов)",
        x=840, y=1040,
        field_updates={
            "memory_base": "",
            "top_k": 3,
            "filter_by_session": False,
        },
    )

    # =========================================================================
    # ВЕТВЛЕНИЕ IF-ELSE + RAG-КОНСУЛЬТАЦИЯ + AGENT C MCP TOOLS (ZONE 3)
    # =========================================================================
    n_cls_prompt = make_node(
        catalog, "models_and_agents", "Prompt Template",
        "Prompt-classifier", "Промпт-классификатор (CONSULT vs EVAL)",
        x=420, y=1400,
        field_updates={
            "template": (
                "Классифицируй реплику кандидата на техническом собеседовании.\n"
                "Верни ТОЛЬКО одно слово:\n"
                "- CONSULT — если кандидат просит объяснить тему, спрашивает 'а как правильно?' или просит подсказку.\n"
                "- EVAL — если кандидат отвечает на вопрос или присылает код Python.\n\n"
                "Реплика: {user_text}"
            )
        },
        prompt_vars=["user_text"],
    )

    n_cls_llm = make_node(
        catalog, "models_and_agents", "LanguageModelComponent",
        "LanguageModel-classifier", "LLM Классификатор (llama-server)",
        x=840, y=1400,
        field_updates={
            "model": LOCAL_MODEL_SELECTION,
            "provider": "OpenAI",
            "model_name": "local-model",
            "api_key": "",
            "temperature": 0.0,
        },
    )

    n_if_else = make_node(
        catalog, "flow_controls", "ConditionalRouter",
        "ConditionalRouter-ifelse", "If-Else (Консультация или Оценка)",
        x=1260, y=1400,
        field_updates={
            "operator": "contains",
            "match_text": "CONSULT",
            "case_sensitive": False,
            "default_route": "false_result",
        },
        show_updates={
            "true_case_message": True,
            "false_case_message": True,
        },
        advanced_updates={
            "true_case_message": False,
            "false_case_message": False,
        },
    )

    # Ветка True: RAG-консультация
    n_consult_prompt = make_node(
        catalog, "models_and_agents", "Prompt Template",
        "Prompt-consult", "Промпт RAG-консультации",
        x=1720, y=1180,
        field_updates={
            "template": (
                "Ты — Senior Tech Lead и наставник. Кандидат попросил объяснить тему.\n"
                "Отвечай СТРОГО на основе контекста базы знаний (Knowledge RAG).\n\n"
                "Контекст базы знаний:\n{rag_context}\n\n"
                "Факты о кандидате (Memory):\n{memory_facts}\n\n"
                "Запрос кандидата:\n{question}"
            )
        },
        prompt_vars=["rag_context", "memory_facts", "question"],
    )

    n_consult_llm = make_node(
        catalog, "models_and_agents", "LanguageModelComponent",
        "LanguageModel-consult", "LLM Консультант (llama-server)",
        x=2140, y=1180,
        field_updates={
            "model": LOCAL_MODEL_SELECTION,
            "provider": "OpenAI",
            "model_name": "local-model",
            "api_key": "",
            "temperature": 0.1,
        },
    )

    n_out_consult = make_node(
        catalog, "input_output", "ChatOutput",
        "ChatOutput-consult", "Ответ консультации (Chat Output)",
        x=2560, y=1180,
    )

    # Ветка False: Агент оценки + FastMCP Tools
    n_eval_prompt = make_node(
        catalog, "models_and_agents", "Prompt Template",
        "Prompt-eval", "Промпт оценки ответа",
        x=1720, y=1600,
        field_updates={
            "template": (
                "Оцени ответ кандидата с опорой на эталон RAG и при необходимости проверь код / запиши оценку через MCP.\n\n"
                "Эталон из базы знаний (RAG):\n{rag_context}\n\n"
                "Память о кандидате:\n{memory_facts}\n\n"
                "Ответ кандидата:\n{answer}"
            )
        },
        prompt_vars=["rag_context", "memory_facts", "answer"],
    )

    mcp_outputs = [
        {
            "allows_loop": False,
            "cache": False,
            "display_name": "Toolset",
            "group_outputs": False,
            "method": "to_toolkit",
            "name": "component_as_tool",
            "selected": "Tool",
            "types": ["Tool"],
        }
    ]
    n_mcp_tools = make_node(
        catalog, "models_and_agents", "MCPTools",
        "MCPTools-fastmcp", "MCP Tools (FastMCP :9000/mcp)",
        x=1720, y=1960,
        field_updates={
            "mcp_server": {
                "name": "ai_mock_interviewer_mcp",
                "config": {"url": "http://127.0.0.1:9000/mcp"},
            },
            "use_cache": False,
            "verify_ssl": False,
        },
        outputs_override=mcp_outputs,
        tool_mode=True,
    )

    n_agent_eval = make_node(
        catalog, "models_and_agents", "Agent",
        "Agent-evaluator", "Агент-интервьюер (Agent + FastMCP)",
        x=2140, y=1600,
        field_updates={
            "model": LOCAL_MODEL_SELECTION,
            "api_key": "",
            "stream": False,
            "add_calculator_tool": False,
            "add_current_date_tool": False,
            "system_prompt": (
                "Ты — Senior Tech Lead, проводящий техническое собеседование.\n"
                "1. Проверяй ответ кандидата строго по предоставленному эталону RAG.\n"
                "2. Если в ответе есть Python-код — вызови MCP-инструмент check_python_syntax.\n"
                "3. Сохрани оценку и адаптируй уровень через MCP-инструмент record_score_and_adapt_level.\n"
                "4. Если нужно сохранить важный навык или пробел — вызови save_candidate_fact.\n"
                "5. Выдай кандидату оценку (1-10) и конструктивный фидбек."
            ),
        },
    )

    n_out_eval = make_node(
        catalog, "input_output", "ChatOutput",
        "ChatOutput-eval", "Ответ оценки и MCP (Chat Output)",
        x=2560, y=1600,
    )

    # =========================================================================
    # ПАКЕТНАЯ ОБРАБОТКА (ZONE 4: Batch Run / BatchLLM)
    # =========================================================================
    n_batch_file = make_node(
        catalog, "files_and_knowledge", "File",
        "File-batch-answers", "Ответы на пакетную проверку (batch_answers.csv)",
        x=0, y=1950,
        field_updates={"path": [batch_file_path]},
    )

    n_to_df = make_node(
        catalog, "processing", "TypeConverterComponent",
        "TypeConverter-df", "Преобразование в DataFrame",
        x=420, y=1950,
        field_updates={"output_type": "Table", "auto_parse": True},
        outputs_override=[
            {
                "allows_loop": False,
                "cache": True,
                "display_name": "DataFrame",
                "method": "convert_to_dataframe",
                "name": "dataframe_output",
                "selected": "Table",
                "types": ["Table"],
            }
        ],
    )

    n_batch_run = make_node(
        catalog, "llm_operations", "BatchRunComponent",
        "BatchRun-evaluator", "Batch Run (Пакетная LLM-оценка)",
        x=840, y=1950,
        field_updates={
            "model": LOCAL_MODEL_SELECTION,
            "api_key": "",
            "column_name": "text",
            "output_column_name": "model_response",
            "batch_size": 3,
            "system_message": (
                "Ты — технический интервьюер. Оцени ответ кандидата по шкале от 1 до 10 "
                "и дай краткий комментарий в 1-2 предложениях на русском языке."
            ),
        },
    )

    n_batch_parser = make_node(
        catalog, "processing", "ParserComponent",
        "Parser-batch", "Форматирование отчета BatchLLM",
        x=1260, y=1950,
        field_updates={
            "mode": "Parser",
            "pattern": "Тема: {topic} | Оценка модели: {model_response}",
            "sep": "\n\n",
        },
    )

    n_out_batch = make_node(
        catalog, "input_output", "TextOutput",
        "TextOutput-batch", "Пакетный отчет (Text Output)",
        x=1680, y=2250,
    )

    nodes = [
        n_chat_in, n_kb_file, n_split, n_kb_ingest, n_kb_retrieve, n_rag_parser,
        n_fact_prompt, n_fact_llm, n_mem_store, n_mem_retrieve, n_memory_base,
        n_cls_prompt, n_cls_llm, n_if_else,
        n_consult_prompt, n_consult_llm, n_out_consult,
        n_eval_prompt, n_mcp_tools, n_agent_eval, n_out_eval,
        n_batch_file, n_to_df, n_batch_run, n_batch_parser, n_out_batch,
    ]

    # =========================================================================
    # СВЯЗИ (EDGES)
    # =========================================================================
    edges = [
        # Zone 1: Knowledge (Ingest + Retrieve)
        make_edge(n_kb_file, "message", n_split, "data_inputs"),
        make_edge(n_split, "dataframe", n_kb_ingest, "input_df"),
        make_edge(n_chat_in, "message", n_kb_retrieve, "search_query"),
        make_edge(n_kb_retrieve, "retrieve_data", n_rag_parser, "input_data"),

        # Zone 2: LLM Memory Preprocessing + Store & Retrieve
        make_edge(n_chat_in, "message", n_fact_prompt, "candidate_message"),
        make_edge(n_fact_prompt, "prompt", n_fact_llm, "input_value"),
        make_edge(n_fact_llm, "text_output", n_mem_store, "message"),
        make_edge(n_chat_in, "message", n_memory_base, "search_query"),

        # Zone 3: Classifier + If-Else Router
        make_edge(n_chat_in, "message", n_cls_prompt, "user_text"),
        make_edge(n_cls_prompt, "prompt", n_cls_llm, "input_value"),
        make_edge(n_cls_llm, "text_output", n_if_else, "input_text"),
        make_edge(n_chat_in, "message", n_if_else, "true_case_message"),
        make_edge(n_chat_in, "message", n_if_else, "false_case_message"),

        # True branch -> RAG Consultation
        make_edge(n_if_else, "true_result", n_consult_prompt, "question"),
        make_edge(n_rag_parser, "parsed_text", n_consult_prompt, "rag_context"),
        make_edge(n_mem_retrieve, "messages_text", n_consult_prompt, "memory_facts"),
        make_edge(n_consult_prompt, "prompt", n_consult_llm, "input_value"),
        make_edge(n_consult_llm, "text_output", n_out_consult, "input_value"),

        # False branch -> Agent + FastMCP Tools
        make_edge(n_if_else, "false_result", n_eval_prompt, "answer"),
        make_edge(n_rag_parser, "parsed_text", n_eval_prompt, "rag_context"),
        make_edge(n_mem_retrieve, "messages_text", n_eval_prompt, "memory_facts"),
        make_edge(n_eval_prompt, "prompt", n_agent_eval, "input_value"),
        make_edge(n_mcp_tools, "component_as_tool", n_agent_eval, "tools"),
        make_edge(n_agent_eval, "response", n_out_eval, "input_value"),

        # Zone 4: Batch Run (BatchLLM)
        make_edge(n_batch_file, "message", n_to_df, "input_data"),
        make_edge(n_to_df, "dataframe_output", n_batch_run, "df"),
        make_edge(n_batch_run, "batch_results", n_batch_parser, "input_data"),
        make_edge(n_batch_parser, "parsed_text", n_out_batch, "input_value"),
    ]

    return {
        "data": {
            "edges": edges,
            "nodes": nodes,
            "viewport": {"x": 0, "y": 0, "zoom": 0.45},
        },
        "description": (
            "AI Mock Interviewer v7.0 на LangFlow 1.14.1: Knowledge (RAG), "
            "Memory с LLM-предобработкой + MemoryBase, If-Else (ConditionalRouter), "
            "Batch Run (BatchLLM) и Agent с FastMCP-сервером (http://127.0.0.1:9000/mcp)."
        ),
        "endpoint_name": "ai-mock-interviewer-v7",
        "is_component": False,
        "last_tested_version": "1.14.1",
        "name": "AI Mock Interviewer (LangFlow + FastMCP)",
        "tags": ["rag", "memory", "if-else", "batch", "mcp", "fastmcp"],
    }


def main() -> None:
    flow_payload = build_flow()
    with OUTPUT_FLOW_PATH.open("w", encoding="utf-8") as f:
        json.dump(flow_payload, f, ensure_ascii=False, indent=2)
    print(f"✅ Поток сохранен в {OUTPUT_FLOW_PATH}")
    print(f"   Узлов: {len(flow_payload['data']['nodes'])}, Рёбер: {len(flow_payload['data']['edges'])}")


if __name__ == "__main__":
    main()
