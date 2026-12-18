# AI Mock Interviewer

Агентный тренажер технических собеседований для Python-разработчиков.  

---

## 📌 Архитектура ДЗ №1 (Модуль 01)

* **Инференс:** Локальный запуск компактных моделей ($\le 4\text{B}$) через `llama-server` с аппаратным ускорением Apple Metal.
* **Протокол вызова функций (Tools):** Без использования нативного Function Calling/MCP. Агент генерирует маркеры `$call$func_name(args)$call$`, которые парсятся диспетчером Python.
* **Автономный цикл (ReAct):** Результат выполнения локальной функции сразу возвращается в контекст модели без ожидания ввода от пользователя.
* **Логирование:** Сохранение полной стенограммы сессии в файлы `interview_<model>_<timestamp>.log`.
* **Отчет:** `LAB_01_CONCLUSIONS.md`.

---

## 📌 Архитектура ДЗ №2 (Модули 02–03)

* **Фреймворк:** `LangChain` на базе LCEL (`prompt | llm | parser | custom_cell`).
* **Память фактов (Fact Memory):** Долговременное хранение профиля кандидата и статуса вопросов в файле `memory.json` (вместо тяжелой истории сообщений).
* **Собственная ячейка (Custom CELL):** Изолированный вывод служебных данных (оценка, тема, синхронизация памяти) отдельно от реплик интервьюера.
* **Непрерывность сессий (Resume):** При перезапуске агент считывает `memory.json`, пропускает уже отвеченные вопросы и сразу продолжает диалог с оставшихся.
* **Отчет:** `LAB_02_CONCLUSIONS.md`.

---

## 📌 Архитектура ДЗ №3 (Модули 04–05)

* **Гибридная память (3 уровня):** Оконная память последних реплик (`BufferWindowMemory`, $k=2$) + суммаризирующая память (`SummaryMemory` через LLM) + файловая память фактов и уровня в `memory_v3.json`.
* **Условное ветвление (`RunnableBranch`):** Классификация реплики через `PydanticOutputParser` (`intent`, `sentiment`, `has_code`) и маршрутизация по 5 веткам (эмпатия при усталости/негативе, выдача подсказки, оценка уровней Junior / Middle / Senior).
* **Адаптивная сложность:** Динамическое повышение или понижение уровня кандидата (`junior` $\leftrightarrow$ `middle` $\leftrightarrow$ `senior`) в зависимости от оценок.
* **Инструменты `@tool`:** Набор типизированных инструментов (`fetch_question_by_level`, `get_topic_hint`, `check_python_syntax` с AST-разбором кода, `record_score_and_adapt_level`).
* **Отчет:** `LAB_03_CONCLUSIONS.md`.

---

## 📌 Архитектура ДЗ №5 (Модуль 06)

* **RAG (Retrieval-Augmented Generation):** Локальная векторная база знаний на базе `ChromaDB` и модели эмбеддингов `SentenceTransformers ('all-MiniLM-L6-v2')`, наполняемая из `knowledge_base.json`.
* **Query Expansion (Расширение запроса):** Шаг на базе LLM (`expand_query`), обогащающий ввод кандидата ключевыми техническими понятиями и синонимами перед векторным поиском в ChromaDB.
* **Двусторонний цикл RAG:**
  * **RAG-Evaluator:** Сопоставление ответов кандидата с эталонным контекстом базы знаний и рубрикой оценивания для исключения галлюцинаций модели и объективного скоринга.
  * **RAG-Consultant:** Режим технической консультации («А как правильно?», «Объясни подробнее») со строгим ответом по материалам базы знаний.
* **Интеграция:** Сохранение многоуровневой памяти в `memory_v5.json`, AST-проверка кода через `@tool` и визуализация сервисной ячейки `CustomServiceOutputCell`.
* **Отчет:** `LAB_05_CONCLUSIONS.md`.

---

## 📌 Архитектура ДЗ №6 (Модуль 07)

* **Оркестрация на LangGraph (`StateGraph`):** Вся логика ЛР 5 (выбор вопроса, ввод ответа, классификация, `Query Expansion`, `RAG`, ветвление оценки/консультации и обновление памяти) перенесена в циклический граф состояний `InterviewState`.
* **Инструмент в графе (`ToolNode`):** AST-проверка присланного Python-кода вынесена в стандартный узел `ToolNode([check_python_syntax])` с условным переходом `route_after_classify` и редьюсером `add_messages`.
* **Два цикла возврата и checkpointer:** Компиляция с `InMemorySaver` и условными рёбрами `next_question` (переход к следующему вопросу) и `retry_same` (повторный ответ после RAG-консультации или подсказки).
* **Визуализация и режимы:** Поддержка `--graph` (Mermaid / ASCII / PNG), `--demo` и интерактивного режима с сохранением фактов в `memory_v6.json`.
* **Отчет:** `LAB_06_CONCLUSIONS.md`.

---

## 📌 Архитектура ДЗ №7 (Модули 08–11: LangFlow + FastMCP)

* **FastMCP-сервер (`mcp_interview_server.py`):** Выделенный сервер инструментов предыдущих работ (вопросы, подсказки, AST-проверка кода, запись оценок и фактов) по стандарту **Streamable HTTP** (`http://127.0.0.1:9000/mcp`).
* **Поток LangFlow 1.14.1 (`langflow_interview_agent.json`):**
  * **Knowledge (RAG):** `File` (`knowledge_docs/interview_knowledge_base.txt`) $\to$ `SplitText` $\to$ `Knowledge (Ingest / Retrieve)`.
  * **Memory с LLM-предобработкой:** Извлечение технических фактов LLM перед `Memory (Store / Retrieve)` и поддержка `MemoryBase` (`/api/v1/memories/`).
  * **If-Else (`ConditionalRouter`):** Маршрутизация между RAG-консультацией (`CONSULT`) и агентом оценки с `MCPTools` (`EVAL`).
  * **Batch Run (`BatchLLM`):** Пакетная оценка ответов из `batch_answers.csv` (исходник — `batch_answers.json`) через `TypeConverter (Table)` и `BatchRunComponent`.
* **Локальный шлюз и запуск:** Единый OpenAI-совместимый шлюз `local_openai_gateway.py` (`:8081`, объединяющий `llama-server :8080` и локальные эмбеддинги `all-MiniLM-L6-v2`) и скрипт `start_langflow.sh` с настройками локального доступа в LangFlow 1.14.1.
* **Отчет:** `LAB_07_CONCLUSIONS.md`.

---

## 🛠️ Структура проекта

```text
AI_Mock_Interviewer/
├── models/                                      # Локальные GGUF-модели (в .gitignore)
├── chroma_db/                                   # Векторная база ChromaDB (генерируется автоматически)
├── knowledge_docs/interview_knowledge_base.txt  # [ДЗ-7] Документы базы знаний для LangFlow Knowledge
├── knowledge_base.json                          # [ДЗ-5/6] Эталонная база знаний и рубрик оценки RAG
├── batch_answers.csv                            # [ДЗ-7] Табличный набор ответов для Batch Run (Table)
├── batch_answers.json                           # [ДЗ-7] Исходный JSON-набор ответов для Batch Run
├── interview_agent.py                           # [ДЗ-1] Консольный агент на чистом Python
├── interview_agent_v2.py                        # [ДЗ-2] Агент на LangChain LCEL с памятью и Custom CELL
├── memory.json                                  # [ДЗ-2] Память фактов кандидата
├── interview_agent_v3.py                        # [ДЗ-3] Агент с Window+Summary памятью, RunnableBranch и @tool
├── memory_v3.json                               # [ДЗ-3] Гибридная память (уровень, окно k=2, сводка)
├── interview_agent_v5.py                        # [ДЗ-5] Агент с RAG (ChromaDB + Query Expansion)
├── memory_v5.json                               # [ДЗ-5] Состояние диалога с поддержкой RAG
├── interview_agent_v6.py                        # [ДЗ-6] Циклический LangGraph StateGraph + ToolNode
├── memory_v6.json                               # [ДЗ-6] Состояние и банк вопросов для LangGraph
├── local_openai_gateway.py                      # [ДЗ-7] Локальный шлюз LLM (:8080) + Embeddings (:8081)
├── start_langflow.sh                            # [ДЗ-7] Запуск LangFlow 1.14.1 с флагами локального контура
├── mcp_interview_server.py                      # [ДЗ-7] FastMCP-сервер инструментов (Streamable HTTP :9000)
├── test_mcp_client.py                           # [ДЗ-7] Клиент проверки FastMCP-сервера
├── build_langflow_json.py                       # [ДЗ-7] Генератор потока для LangFlow 1.14.1
├── langflow_interview_agent.json                # [ДЗ-7] Поток LangFlow (RAG, Memory, If-Else, Batch, MCP)
├── run_flow_v7.py                               # [ДЗ-7] Импорт и запуск потока через REST API LangFlow
├── setup_langflow_memory.py                     # [ДЗ-7] Настройка Memory Base с LLM-предобработкой
├── memory_v7.json                               # [ДЗ-7] Память фактов и вопросов для FastMCP
├── LAB_01_CONCLUSIONS.md                        # Отчет по ДЗ-1
├── LAB_02_CONCLUSIONS.md                        # Отчет по ДЗ-2
├── LAB_03_CONCLUSIONS.md                        # Отчет по ДЗ-3
├── LAB_05_CONCLUSIONS.md                        # Отчет по ДЗ-5
├── LAB_06_CONCLUSIONS.md                        # Отчет по ДЗ-6
├── LAB_07_CONCLUSIONS.md                        # Отчет по ДЗ-7 (LangFlow + FastMCP)
├── .gitignore                                   # Игнорирование весов моделей, логов, .venv и .venv_langflow
└── README.md                                    # Документация проекта
```

---

## 🚀 Быстрый запуск

### 1. Перемещение моделей в проект
Поместите скачанные файлы `.gguf` в папку `models/`:
* `models/qwen2.5-3b-instruct-q4_k_m.gguf`
* `models/Llama-3.2-3b-instruct-q4_k_m.gguf`

### 2. Запуск локального инференса (Терминал 1)
```bash
# Для модели Qwen 2.5:
llama-server -m models/qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99 -c 4096 --port 8080

# Для модели Llama 3.2:
llama-server -m models/Llama-3.2-3b-instruct-q4_k_m.gguf -ngl 99 -c 4096 --port 8080
```

### 3. Запуск агента-интервьюера (Терминал 2)

```bash
# Лабораторная 1 (Консольный агент на чистом Python):
python3 interview_agent.py qwen

# Лабораторная 2 (LangChain LCEL + память в файле memory.json):
python3 interview_agent_v2.py

# Лабораторная 3 (Гибридная память, RunnableBranch и @tool):
python3 interview_agent_v3.py
python3 interview_agent_v3.py --demo

# Лабораторная 5 (RAG на ChromaDB, Query Expansion и консультация):
source .venv/bin/activate
python3 interview_agent_v5.py
python3 interview_agent_v5.py --demo

# Лабораторная 6 (LangGraph StateGraph + RAG + ToolNode + InMemorySaver):
source .venv/bin/activate
python3 interview_agent_v6.py --graph
python3 interview_agent_v6.py --demo
python3 interview_agent_v6.py

# Лабораторная 7 (LangFlow 1.14.1 + FastMCP Server):
# 1) Локальный шлюз LLM + Embeddings (порт 8081, в отдельном терминале):
.venv/bin/python3 local_openai_gateway.py
# 2) FastMCP-сервер (в отдельном терминале):
.venv_langflow/bin/python mcp_interview_server.py --port 9000
# 3) Проверка FastMCP:
.venv_langflow/bin/python test_mcp_client.py
# 4) LangFlow с локальным шлюзом (в отдельном терминале):
./start_langflow.sh
# 5) Импорт потока, настройка Memory Base, демо-запуск и Batch Run:
.venv_langflow/bin/python run_flow_v7.py --import
.venv_langflow/bin/python setup_langflow_memory.py --flow-id <UUID_ПОТОКА>
.venv_langflow/bin/python run_flow_v7.py --demo
.venv_langflow/bin/python run_flow_v7.py --batch
```

---

## 🧩 Реализованные инструменты (Tools)

1. `get_question(topic, level)` — получение вопроса из базы знаний (Python, SQL, Algorithms).
2. `check_code(task_name, code)` — эмуляция проверки решения на тест-кейсах.
3. `record_score(topic, score)` — сохранение балла в протокол.
4. `finish_interview()` — подведение итогов и формирование финального вердикта.