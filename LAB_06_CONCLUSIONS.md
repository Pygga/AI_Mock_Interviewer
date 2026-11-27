# Отчет и выводы по Лабораторной работе №6

## 1. Цель работы
Перенести всю логику агентного тренажера **AI Mock Interviewer** из Лабораторной работы №5 (двусторонний RAG на базе ChromaDB, Query Expansion, многоуровневая память, адаптивная сложность вопросов и проверка кода) в архитектуру **LangGraph (`StateGraph`)** на основе материалов **Занятия 07**.

**Ключевые задачи:**
1. Описать единое типизированное состояние графа `InterviewState` (`TypedDict` + редьюсер `add_messages` для переписки LLM и инструментов).
2. Заменить внешний цикл `while` и `RunnableBranch` из ЛР 5 на явные **узлы (`Nodes`)** и **условные рёбра (`Conditional Edges`)** с двумя циклами возврата внутри самого графа.
3. Вынести AST-проверку кода Python (`check_python_syntax`) в стандартный узел `ToolNode` из `langgraph.prebuilt`.
4. Подключить чекпоинтер `InMemorySaver` при компиляции графа и сохранить совместимость с долговременной памятью (`memory_v6.json`, `BufferWindow k=2`, `SummaryMemory`).
5. Реализовать режим визуализации графа (`--graph`) и автоматический демонстрационный сценарий (`--demo`).

---

## 2. Архитектура графа LangGraph (`StateGraph`)
Разработка выполнена по 4-шаговому шаблону из примеров Занятия 07 (`01`–`09`):
1. **State:** класс `InterviewState(TypedDict, total=False)` хранит текущий вопрос, ответ кандидата, результаты классификации, расширенный поисковый запрос, извлеченные документы RAG, список `messages: Annotated[list, add_messages]`, результат `ToolNode`, выбранную ветку и адаптивный уровень знаний.
2. **Nodes:**
   * `select_question` — выбор следующего вопроса из `memory_v6.json` с учетом адаптивного уровня (`junior` / `middle` / `senior`) или очереди `--demo`.
   * `ask_candidate` — интерактивный ввод ответа (с поддержкой многострочной вставки и `:code`) либо подача очередного шага в `--demo`.
   * `classify_input` — определение намерения (`intent`), тональности (`sentiment`), наличия кода (`has_code`) и формирование `AIMessage(tool_calls=...)`, если обнаружен код Python.
   * `tools` (`ToolNode([check_python_syntax])`) — стандартный узел LangGraph для выполнения AST-анализа присланного кода и возврата `ToolMessage`.
   * `query_expansion` — извлечение результата `ToolMessage` (если вызывался) и расширение поискового запроса через LLM.
   * `rag_retrieve` — поиск 2 наиболее релевантных документов в `ChromaDB` (`SentenceTransformers all-MiniLM-L6-v2`).
   * **6 специализированных узлов ответа:** `rag_consult_node`, `empathy_support_node`, `rag_hint_node`, `eval_senior_node`, `eval_junior_node`, `eval_middle_node`.
   * `update_memory_and_render` — запись оценки через `@tool record_score_and_adapt_level`, обновление `BufferWindow (k=2)` и `SummaryMemory`, сохранение `memory_v6.json` и отрисовка изолированной сервисной ячейки CELL.
   * `finish_interview` — вывод итоговой статистики и журнала шагов.
3. **Edges и два цикла возврата:**
   * `route_after_select`: к вопросу (`ask_candidate`) или на завершение (`finish_interview`).
   * `route_after_ask`: к классификации (`classify_input`) или выход по команде пользователя.
   * `route_after_classify`: если в `messages[-1]` есть `tool_calls` $\to$ в узел `tools` (`ToolNode`), иначе сразу в `query_expansion`.
   * `route_by_intent_and_level`: направляет поток в один из 6 узлов ответа в зависимости от `intent`, `sentiment` и уровня знаний в памяти.
   * `route_next_turn`: если текущий вопрос оценен (`question_completed=True`) $\to$ цикл возврата `next_question` к `select_question`; если была RAG-консультация или подсказка $\to$ цикл возврата `retry_same` к `ask_candidate` (повторная попытка без переключения вопроса); если вопросы кончились или завершен `--demo` $\to$ `finish_interview`.
4. **Compile:** `graph.compile(checkpointer=InMemorySaver())` с передачей `thread_id` и `recursion_limit=100`.

### Визуализация схемы графа (режим `--graph`)
Ниже приведена Mermaid-схема графа, сформированная из `app.get_graph().draw_mermaid()`:

```mermaid
flowchart TD
    __start__(["__start__"]) --> select_question["select_question"]
    select_question -. "ask" .-> ask_candidate["ask_candidate"]
    select_question -. "finish" .-> finish_interview["finish_interview"]
    ask_candidate -. "classify" .-> classify_input["classify_input"]
    ask_candidate -. "finish" .-> finish_interview
    classify_input -. "tools" .-> tools["tools (ToolNode)"]
    classify_input -. "expand" .-> query_expansion["query_expansion"]
    tools --> query_expansion
    query_expansion --> rag_retrieve["rag_retrieve"]
    rag_retrieve -. "consult" .-> rag_consult_node["rag_consult_node"]
    rag_retrieve -. "empathy" .-> empathy_support_node["empathy_support_node"]
    rag_retrieve -. "hint" .-> rag_hint_node["rag_hint_node"]
    rag_retrieve -. "senior" .-> eval_senior_node["eval_senior_node"]
    rag_retrieve -. "junior" .-> eval_junior_node["eval_junior_node"]
    rag_retrieve -. "middle" .-> eval_middle_node["eval_middle_node"]
    rag_consult_node --> update_memory_and_render["update_memory_and_render"]
    empathy_support_node --> update_memory_and_render
    rag_hint_node --> update_memory_and_render
    eval_senior_node --> update_memory_and_render
    eval_junior_node --> update_memory_and_render
    eval_middle_node --> update_memory_and_render
    update_memory_and_render -. "next_question" .-> select_question
    update_memory_and_render -. "retry_same" .-> ask_candidate
    update_memory_and_render -. "finish" .-> finish_interview
    finish_interview --> __end__(["__end__"])
```

---

## 3. Интеграция RAG, памяти и `ToolNode`

1. **Двусторонний RAG внутри узлов графа:**
   * `query_expansion` и `rag_retrieve` вынесены в отдельные инспектируемые узлы перед маршрутизацией ответа.
   * Благодаря этому как оценочные узлы (`eval_*`), так и консультационные узлы (`rag_consult_node`, `rag_hint_node`, `empathy_support_node`) получают уже обогащенный и проверенный контекст из `ChromaDB` (`knowledge_base.json`).
2. **Использование `ToolNode` (`langgraph.prebuilt`):**
   * По образцу примера `langgraph_ex_08_LLM_toolNode.py` из Занятия 07, при наличии Python-кода в ответе кандидата узел `classify_input` формирует `AIMessage` с `tool_calls`.
   * Условное ребро `route_after_classify` переводит выполнение в `ToolNode([check_python_syntax])`, который автоматически выполняет AST-анализ кода и возвращает `ToolMessage` в `state["messages"]`.
3. **Многоуровневая память:**
   * **Оперативное состояние сессии:** сохраняется в графе с помощью `InMemorySaver` (`thread_id="interview-v6"`).
   * **Долговременное состояние:** синхронизируется с диском в `memory_v6.json` (профиль кандидата, `current_level`, `completed_questions`, `window_buffer` на `k=2` реплик и сжатая сводка `dialogue_summary`).

---

## 4. Режимы запуска и проверка работы

* **Проверка схемы графа (без запуска LLM):**
  ```bash
  .venv/bin/python3 interview_agent_v6.py --graph
  ```
  Выводит структуру графа в формате Mermaid (и при наличии `grandalf` / интернета — ASCII и `langgraph_v6.png`).
* **Демонстрационный прогон (`--demo`, требуется `llama-server` на порту 8080):**
  ```bash
  .venv/bin/python3 interview_agent_v6.py --demo
  ```
  Проводит 3 шага подряд внутри одного запуска `app.invoke`:
  1. Запрос RAG-консультации по SQL (`WHERE vs HAVING` и `B-Tree`) $\to$ `rag_consult_node` $\to$ возврат по циклу.
  2. Ответ про GIL с функцией Python $\to$ вызов `ToolNode([check_python_syntax])` $\to$ оценка в `eval_middle_node` $\to$ повышение уровня `middle -> senior`.
  3. Ответ на Senior-вопрос по `asyncio` Event Loop $\to$ проверка против RAG-эталона в `eval_senior_node` $\to$ выход в `finish_interview`.
* **Интерактивный режим:**
  ```bash
  .venv/bin/python3 interview_agent_v6.py
  ```

---

## 5. Сравнение подходов (Лабораторная 5 vs Лабораторная 6)

| Критерий | Лабораторная №5 (`interview_agent_v5.py`) | Лабораторная №6 (`interview_agent_v6.py`) |
| :--- | :--- | :--- |
| **Оркестрация цикла** | Внешний императивный цикл `while True` в Python | Декларативный циклический `StateGraph` в LangGraph |
| **Ветвление логики** | `RunnableBranch` внутри линейной цепочки | Условные рёбра `add_conditional_edges` и 6 узлов ответа |
| **Вызов проверки кода** | Прямой вызов `.invoke()` внутри Python-класса | Стандартный узел `ToolNode([check_python_syntax])` и `add_messages` |
| **Повторная попытка (консультация / подсказка)** | Флаг `question_completed` во внешнем цикле | Явное ребро возврата `retry_same -> ask_candidate` на графе |
| **Хранение состояния хода выполнения** | Локальные переменные цикла + файл памяти | `InterviewState` + чекпоинтер `InMemorySaver` + `memory_v6.json` |
| **Визуализация архитектуры** | Только текстовая схема в отчете | Нативная генерация Mermaid / ASCII / PNG командой `--graph` |

---

## 6. Итоговые выводы
1. **Прозрачность и управляемость:** перенос конвейера на `LangGraph` сделал все этапы обработки ответа — от ввода и AST-проверки кода до RAG-поиска и возврата к следующему вопросу — наглядными, детерминированными и инспектируемыми узлами графа.
2. **Единая архитектура цикла:** отказ от внешнего `while` в пользу циклического `StateGraph` с условными переходами `next_question` и `retry_same` позволяет гибко управлять диалогом и сохранять снимки состояния через `InMemorySaver`.
3. **Сохранение всей функциональности RAG:** перенос на граф полностью сохранил точность векторного поиска в `ChromaDB`, пользу шага `Query Expansion`, двусторонний режим (оценка по эталону + консультация) и изолированную сервисную ячейку вывода.
