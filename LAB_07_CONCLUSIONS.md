# Отчет и выводы по Лабораторной работе №7

## 1. Цель работы
Перенести агентный тренажер **AI Mock Interviewer** на визуальную платформу оркестрации **LangFlow (1.14.1)** с подключением внешнего **FastMCP-сервера**, реализующего инструменты предыдущих лабораторных работ.

**Чек-лист требований задания (`06_доманяя_работа_2026_12_11.txt`):**
1. **Долгосрочная память Knowledge (RAG):** загрузка эталонной базы знаний (`knowledge_docs/interview_knowledge_base.txt`) через `File -> SplitText -> Knowledge (Ingest)` и извлечение релевантного контекста в `Knowledge (Retrieve)`.
2. **Память с LLM-предобработкой (Memory):** выделение ключевых технических фактов о кандидате через отдельный вызов LLM перед сохранением в `Memory (Store, session_id="candidate_facts")`, а также поддержка векторной `MemoryBase` (скрипт настройки `/api/v1/memories/` с `preprocessing=True`).
3. **Элемент условия If-Else (`ConditionalRouter`):** маршрутизация диалога между веткой RAG-консультации (`CONSULT`) и веткой оценки с MCP-инструментами (`EVAL`).
4. **Пакетная обработка `Batch Run` (`BatchLLM`):** пакетная оценка списка ответов из файла `batch_answers.csv` (исходник — `batch_answers.json`) через `TypeConverter (Table)` и `BatchRunComponent`.
5. **Подключение MCP-инструментов через FastMCP:** выделенный сервер `mcp_interview_server.py` на базе `FastMCP` с транспортом **Streamable HTTP** (`http://127.0.0.1:9000/mcp`), подключенный к узлу `Agent` через компонент `MCPTools`.

---

## 2. Архитектура FastMCP-сервера и выбор транспорта
В соответствии с материалами Занятия 10–11 (`08_MCP_tools/mcp_transport_slides.pptx`) инструменты из предыдущих лабораторных работ вынесены в отдельный сервис [`mcp_interview_server.py`](mcp_interview_server.py) на базе `mcp.server.fastmcp.FastMCP`.

### Почему выбран Streamable HTTP (а не устаревший SSE)
* **Streamable HTTP** — актуальный стандарт спецификации MCP, использующий единый эндпоинт `POST /mcp` и заголовок сессии `Mcp-Session-Id`.
* В отличие от устаревшего `HTTP+SSE` (`GET /sse` + `POST /messages/`), Streamable HTTP не требует двух раздельных соединений и стабильно работает с современным компонентом `MCPTools` в LangFlow 1.14.1.
* Сервер также поддерживает `--transport sse` и `--transport stdio` (без вывода `print()` в `stdout`, чтобы не нарушать JSON-RPC).

### Реализованные MCP-инструменты (6 шт.)
| Инструмент | Назначение | Работа с состоянием |
| :--- | :--- | :--- |
| `fetch_question_by_level(level)` | Выбирает следующий непройденный вопрос под уровень (`junior` / `middle` / `senior`). | Читает `memory_v7.json` |
| `get_topic_hint(question_id)` | Возвращает методическую подсказку по ID вопроса. | Читает `memory_v7.json` |
| `check_python_syntax(code)` | Проверяет синтаксис присланного кода Python через `ast.parse` и определяет конструкции (`def`, `class`, `try/except`). | Детерминированный AST-анализ |
| `record_score_and_adapt_level(...)` | Сохраняет балл (1–10) и пересчитывает адаптивный уровень кандидата (`>=8` вверх, `<=4` вниз). | Записывает в `memory_v7.json` |
| `save_candidate_fact(fact, category)` | Сохраняет извлеченный LLM факт о навыках или пробелах кандидата с дедупликацией. | Записывает в `memory_v7.json` |
| `get_candidate_memory_profile()` | Возвращает профиль, уровень, пройденные темы и накопленные факты. | Читает `memory_v7.json` |

### Проверка FastMCP вживую (`test_mcp_client.py`)
При запуске сервера (`127.0.0.1:9000`) и клиента проверки `test_mcp_client.py`:
* Получена активная сессия `Mcp-Session-Id`, подтвержден список из **6 инструментов**.
* Проверены вызовы `get_candidate_memory_profile`, `fetch_question_by_level('middle')` и `check_python_syntax` (корректная функция `square` пройдена, ошибочный синтаксис распознан на строке 1).

---

## 3. Архитектура потока LangFlow (`langflow_interview_agent.json`)
Поток сгенерирован скриптом [`build_langflow_json.py`](build_langflow_json.py) на основе актуальных шаблонов установленного **LangFlow 1.14.1** (`26` узлов, `28` связей) и проверен парсером графа `lfx.graph.graph.base.Graph.from_payload()`.

> [!NOTE]
> В LangFlow 1.13+ классический узел `Chroma` переведен в статус `retired` и заменен на единый компонент `Knowledge` (`files_and_knowledge.Knowledge` с режимами `Ingest` / `Retrieve`) и `MemoryBase` (`files_and_knowledge.MemoryBase`). Поток собран именно на актуальных компонентах версии 1.14.1.

### Схема потока (4 функциональные зоны)
```mermaid
flowchart TD
    ChatIn["ChatInput: Реплика кандидата"]

    subgraph Zone1["Зона 1: Knowledge (RAG)"]
        KBFile["File: interview_knowledge_base.txt"] --> Split["SplitText (chunk=800)"]
        Split --> KBIngest["Knowledge (Mode: Ingest)"]
        ChatIn --> KBRetrieve["Knowledge (Mode: Retrieve, k=2)"]
        KBRetrieve --> RAGParser["Parser: rag_context"]
    end

    subgraph Zone2["Зона 2: Память с LLM-предобработкой"]
        ChatIn --> FactPrompt["Prompt: Извлечение факта"]
        FactPrompt --> FactLLM["LanguageModel (llama-server)"]
        FactLLM --> MemStore["Memory (Mode: Store, candidate_facts)"]
        MemRetrieve["Memory (Mode: Retrieve)"]
        ChatIn --> MemBase["MemoryBase (candidate_interview_memory)"]
    end

    subgraph Zone3["Зона 3: If-Else + Консультация + Agent/MCP"]
        ChatIn --> ClsPrompt["Prompt: Классификатор CONSULT / EVAL"]
        ClsPrompt --> ClsLLM["LanguageModel (temp=0)"]
        ClsLLM --> IfElse["If-Else: ConditionalRouter (contains CONSULT)"]
        ChatIn --> IfElse
        IfElse -- "True (CONSULT)" --> ConsultPrompt["Prompt: RAG-консультация"]
        RAGParser --> ConsultPrompt
        MemRetrieve --> ConsultPrompt
        ConsultPrompt --> ConsultLLM["LanguageModel (llama-server)"]
        ConsultLLM --> OutConsult["ChatOutput: Ответ консультации"]

        IfElse -- "False (EVAL)" --> EvalPrompt["Prompt: Контекст оценки"]
        RAGParser --> EvalPrompt
        MemRetrieve --> EvalPrompt
        EvalPrompt --> AgentEval["Agent (Оценка + инструменты)"]
        MCPTools["MCP Tools (FastMCP :9000/mcp)"] --> AgentEval
        AgentEval --> OutEval["ChatOutput: Оценка и запись через MCP"]
    end

    subgraph Zone4["Зона 4: Batch Run (BatchLLM)"]
        BatchFile["File: batch_answers.csv"] --> ToDF["TypeConverter (Table)"]
        ToDF --> BatchRun["BatchRunComponent (column: text)"]
        BatchRun --> BatchParser["Parser: Пакетный отчет"]
        BatchParser --> OutBatch["TextOutput: Итоги Batch Run"]
    end
```

---

## 4. Файлы работы в репозитории
* [`mcp_interview_server.py`](mcp_interview_server.py) — FastMCP-сервер с 6 инструментами собеседования.
* [`test_mcp_client.py`](test_mcp_client.py) — клиент проверки Streamable HTTP MCP-сервера.
* [`build_langflow_json.py`](build_langflow_json.py) — генератор потока на базе каталога компонентов LangFlow 1.14.1.
* [`langflow_interview_agent.json`](langflow_interview_agent.json) — готовый к импорту файл потока LangFlow.
* [`run_flow_v7.py`](run_flow_v7.py) — скрипт для импорта потока (`--import`), обновления настроек существующего потока (`--patch-flow`), демонстрационного прогона (`--demo`), пакетного запуска (`--batch`) и чата через REST API.
* [`setup_langflow_memory.py`](setup_langflow_memory.py) — скрипт создания `Memory Base` с LLM-предобработкой через `/api/v1/memories/`.
* [`local_openai_gateway.py`](local_openai_gateway.py) — единый локальный OpenAI-совместимый шлюз на порту `8081` (`local-model` -> `llama-server :8080`, `all-MiniLM-L6-v2` -> локальные 384-мерные эмбеддинги `SentenceTransformers`).
* [`start_langflow.sh`](start_langflow.sh) — скрипт запуска LangFlow 1.14.1 с нужными флагами для локального контура (`LANGFLOW_AUTO_LOGIN=true`, `LANGFLOW_SSRF_ALLOWED_HOSTS`, `LANGFLOW_PROVIDER_CREDENTIAL_ALLOWED_HOSTS`, `LANGFLOW_RESTRICT_LOCAL_FILE_ACCESS=false`).
* [`knowledge_docs/interview_knowledge_base.txt`](knowledge_docs/interview_knowledge_base.txt) — текстовая база знаний для `Knowledge (RAG)`.
* [`batch_answers.csv`](batch_answers.csv) — табличный набор из 3 ответов для нативной загрузки `Table` в `Batch Run` (сформирован из [`batch_answers.json`](batch_answers.json)).
* [`memory_v7.json`](memory_v7.json) — файл долговременной памяти, используемый FastMCP-сервером.

---

## 5. Пошаговая инструкция по запуску (4 локальных сервиса)

### Шаг 1. Запуск локальной LLM (`llama-server`, Терминал 1)
```bash
cd ~/Projects/AI_Mock_Interviewer
llama-server -m models/*qwen*.gguf -ngl 99 -c 4096 --port 8080
```

### Шаг 2. Запуск локального OpenAI-шлюза LLM + Embeddings (Терминал 2)
```bash
cd ~/Projects/AI_Mock_Interviewer
.venv/bin/python3 local_openai_gateway.py
```

### Шаг 3. Запуск FastMCP-сервера (Терминал 3)
```bash
cd ~/Projects/AI_Mock_Interviewer
.venv_langflow/bin/python mcp_interview_server.py --port 9000
```
*(Для быстрой проверки соединения можно выполнить `.venv_langflow/bin/python test_mcp_client.py` в соседней вкладке).*

### Шаг 4. Запуск LangFlow (Терминал 4)
Скрипт `start_langflow.sh` включает авто-логин, разрешает локальные адреса в политиках SSRF/доступа к ключам и отключает ограничение на локальные файлы:
```bash
cd ~/Projects/AI_Mock_Interviewer
./start_langflow.sh
```

### Шаг 5. Настройка в UI и API, импорт и запуск
```bash
cd ~/Projects/AI_Mock_Interviewer

# 1. Импорт потока langflow_interview_agent.json (выведет FLOW_ID)
.venv_langflow/bin/python run_flow_v7.py --import

# 2. Создание Memory Base с LLM-предобработкой через REST API
.venv_langflow/bin/python setup_langflow_memory.py --flow-id <UUID_ПОТОКА>

# 3. Авто-демонстрация (CONSULT + EVAL) и пакетный прогон (Batch Run)
.venv_langflow/bin/python run_flow_v7.py --demo
.venv_langflow/bin/python run_flow_v7.py --batch
```
> В веб-интерфейсе `http://127.0.0.1:7860`:
> 1. В **Settings -> Model Providers -> OpenAI** укажите **Base URL** `http://127.0.0.1:8081/v1` и явный локальный ключ (например `local-llm-key`), после чего включите модели `local-model` и `all-MiniLM-L6-v2`.
> 2. В **Settings -> MCP Servers** добавьте сервер `http://127.0.0.1:9000/mcp` (Streamable HTTP).
> 3. На схеме загрузите `interview_knowledge_base.txt` и `batch_answers.csv`, создайте базу знаний `interview_kb` (`SQLite Local`, `all-MiniLM-L6-v2`), выберите `candidate_interview_memory` в `Memory Base` и протестируйте сценарии в **Playground** и узле `Batch Run`.

---

## 6. Результаты живого тестирования и нюансы LangFlow 1.14.1

### Проверенные сценарии вживую
1. **Ветка `CONSULT` + `Knowledge (RAG)`:** запрос кандидата о разнице между `WHERE` и `HAVING` в SQL прошёл классификацию (`CONSULT`), `If-Else` направил поток в `Knowledge (Поиск RAG)` по базе `interview_kb` (`SQLite Local`, эмбеддинги `all-MiniLM-L6-v2`, `Parser-rag` с шаблоном `{content}`), и `LLM Консультант` вернул развернутое объяснение с примерами.
2. **Ветка `EVAL` + `Memory` + `FastMCP`:** ответ кандидата про GIL в CPython с примером Python-кода был направлен через `If-Else` в `Агент-интервьюер`. Агент реально вызвал инструменты внешнего сервера FastMCP (`http://127.0.0.1:9000/mcp` по `Streamable HTTP`) — `record_score_and_adapt_level` и `save_candidate_fact`, что зафиксировано в `memory_v7.json`: сохранена запись в `completed_questions`, выполнен переход уровня `middle -> junior`, и добавлен факт о кандидате в `extracted_facts`.
   - **Важное наблюдение по качеству 3B-модели:** вся оркестрация LangFlow и реальные вызовы MCP сработали без сбоев, однако сама компактная модель `Qwen 2.5 3B` допустила фактическую ошибку при оценке ответа о GIL (занизила балл до 2). Это наглядно показывает разницу между надежностью графовой оркестрации и глубиной рассуждений малой локальной модели.
3. **Пакетная обработка `Batch Run` (`BatchLLM`):** пакетная оценка 3 ответов из файла `batch_answers.csv` через `TypeConverter (Table)` и `BatchRunComponent` успешно отработала без ошибок.

### Практические нюансы LangFlow 1.14.1, решенные при развертывании
* **Единый шлюз для LLM и эмбеддингов:** `llama-server` без флага `--embedding` не обслуживает `/v1/embeddings` (а с ним работает только как эмбеддер). Проблему закрыл локальный шлюз `local_openai_gateway.py` на порту `8081`.
* **Политики безопасности LangFlow 1.14.1:** по умолчанию блокируются запросы к `127.0.0.1`, отправка ключей из переменных окружения на нестандартный URL без `http://` в allowlist и чтение файлов вне хранилища пользователя. Для локальной работы эти параметры вынесены в `start_langflow.sh` (`LANGFLOW_SSRF_ALLOWED_HOSTS`, `LANGFLOW_PROVIDER_CREDENTIAL_ALLOWED_HOSTS` с явным `http://`, `LANGFLOW_RESTRICT_LOCAL_FILE_ACCESS=false`), а в узлах LLM очищено поле `api_key` (так как непустая строка ищется как глобальная переменная).
* **Совместимость типов компонентов:** `Knowledge (Retrieve)` возвращает колонку `content` (вместо `text`), `TypeConverter` принимает режим вкладки `Table` (вместо `DataFrame`), а для `File -> Table` надёжнее подавать `.csv` (`batch_answers.csv`), так как `.json` складывается в одну колонку `value`.
* **LLM-предобработка в `Memory Base`:** при создании через `/api/v1/memories/` поле `preproc_model` проверяется по статическому каталогу провайдеров. Указание `gpt-4o-mini` позволяет определить провайдер `OpenAI`, при этом фактические запросы через локальный `OpenAI Base URL` (`http://127.0.0.1:8081/v1`) выполняются локально на `llama-server`.

---

## 7. Сравнение подходов (Лабораторная 6 vs Лабораторная 7)

| Критерий | Лабораторная №6 (LangGraph в коде) | Лабораторная №7 (LangFlow + FastMCP) |
| :--- | :--- | :--- |
| **Способ описания агента** | Python-код (`StateGraph`, узлы и рёбра) | Визуальный JSON-граф (`langflow_interview_agent.json`) |
| **RAG / База знаний** | Локальный класс поверх ChromaDB | Встроенные блоки `File -> SplitText -> Knowledge` |
| **Память диалога** | `InMemorySaver` + `HybridFileMemory` | `Memory (Store/Retrieve)` + `MemoryBase` с LLM-предобработкой |
| **Ветвление** | Условные функции `route_*` в Python | Визуальный блок `If-Else (ConditionalRouter)` |
| **Пакетная обработка** | Последовательный проход `--demo` | Нативный блок `Batch Run` поверх `DataFrame` |
| **Инструменты** | Встроенные `@tool` + `ToolNode` | Внешний микросервис `FastMCP` по `Streamable HTTP` |

---

## 8. Итоговые выводы
1. **Разделение ответственности через MCP:** упаковка инструментов оценки, подсказок, AST-проверки кода и сохранения фактов в отдельный `FastMCP`-сервер делает бизнес-логику независимой от оркестратора — к одному серверу могут подключаться как LangFlow, так и агенты на LangGraph или IDE.
2. **Визуальная оркестрация в LangFlow 1.14.1:** связка `Knowledge`, `Memory` с LLM-предобработкой, `If-Else` (`ConditionalRouter`), `Batch Run` и `MCPTools` позволяет без переписывания кода настраивать промпты, модели и маршруты прямо на схеме потока или через REST API.
3. **Изоляция окружения:** установка `langflow` и `mcp` в отдельное окружение `.venv_langflow` через `uv` сохранила полную работоспособность предыдущих лабораторных работ в `.venv`.
