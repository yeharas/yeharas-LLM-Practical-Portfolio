# Lab 06 (AI-Agents) — Building a Tool-Using AI Agent with Ollama

[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama-blue.svg)](https://ollama.ai/)
[![Framework](https://img.shields.io/badge/Architecture-Tool--Calling%20Agent-orange.svg)](part_a_multi_tool_agent.py)
[![SQLite](https://img.shields.io/badge/Memory-SQLite3-green.svg)](part_b_memory_agent.py)

---

## 1. Objective
The objective of this laboratory activity is to transition from static conversational LLMs to **Autonomous Tool-Using AI Agents** using **Ollama (`llama3.2:3b`)** and **LangChain tool calling**. The session implements:
- An iterative tool-calling loop where the LLM dynamically decides whether to answer directly or invoke external software tools.
- Multi-step desktop tool orchestration across arithmetic calculation (Windows Calculator GUI), date/time, Notepad, file search, file creation, and system specs.
- Short-term, long-term (**SQLite** `student_memory.db`), and working memory persistence with grounded fact extraction.
- Integration of **Lab 05 ChromaDB RAG (`university_docs`)** and **Google Calendar OAuth2 API**.

---

## 2. Tasks and Implementation

Implemented as standalone Python scripts (ordered Part A → Part D):

### Part A: Calculator & Multi-Tool Desktop Agent
- [`part_a_calculator_agent.py`](part_a_calculator_agent.py) — Calculator agent + multi-tool runner (`--demo` and `--calc-only` modes).
- [`part_a_multi_tool_agent.py`](part_a_multi_tool_agent.py) — Clean standalone 6-tool desktop agent (`open_calculator`, `get_date_time`, `open_notepad`, `search_files`, `create_file`, `get_system_info`).

### Part B: Persistent Memory Agent ([`part_b_memory_agent.py`](part_b_memory_agent.py))
- **Short-Term Memory:** Rolling window of recent conversation turns (`chat_history[-10:]`).
- **Long-Term Memory (SQLite):** Extracts grounded user facts via `extract_memories()` + `_is_grounded()`, storing and searching them in `student_memory.db` (`search_student_memory`).
- **Working Memory:** Injects recent SQLite facts and current tool outputs into the active turn's prompt, alongside Windows Calculator (`calculator`).

### Part C: Tool-Augmented RAG Agent ([`part_c_rag_agent.py`](part_c_rag_agent.py))
- Connects to [`../Lab-05-RAG-Pipeline/chroma_db`](../Lab-05-RAG-Pipeline/chroma_db) (`university_docs` collection, `qwen3-embedding:0.6b`) via `search_university_knowledge` alongside `calculator` and `search_student_memory`.

### Part D: Google Calendar + Full Assistant ([`part_d_calendar_agent.py`](part_d_calendar_agent.py))
- Adds **`get_todays_schedule`** and **`create_calendar_event`** using Google Calendar v3 OAuth2 (`credentials.json` + `token.json`), `Asia/Colombo` timezone formatting, and an IPv4 socket fallback (`_ensure_ipv4_socket`) for Windows IPv6 timeouts.

---

## 3. Setup & Running

```powershell
cd Lab-06-AI-Agents
pip install -r requirements.txt

python part_a_multi_tool_agent.py
python part_b_memory_agent.py
python part_c_rag_agent.py
python part_d_calendar_agent.py   # requires credentials.json in Lab-06-AI-Agents/
```

---

## 4. Screenshots & Evidence

| Calculator (`01_Calculator.png`) | Notepad (`02_Notepad_tool.png`) |
| :---: | :---: |
| ![Calculator](screenshots/01_Calculator.png) | ![Notepad](screenshots/02_Notepad_tool.png) |

| System Info (`03_Computer_Specs.png`) | Date & Time (`04_Date_and_time.png`) |
| :---: | :---: |
| ![System Info](screenshots/03_Computer_Specs.png) | ![Date and Time](screenshots/04_Date_and_time.png) |

| File Search (`05_Search_Files.png`) | File Creation (`06_Create_File.png`) |
| :---: | :---: |
| ![File Search](screenshots/05_Search_Files.png) | ![File Creation](screenshots/06_Create_File.png) |

| Short-Term Memory 1 (`07_short-term_memory-1.png`) | Short-Term Memory 2 (`07_short-term_memory-2.png`) |
| :---: | :---: |
| ![Memory 1](screenshots/07_short-term_memory-1.png) | ![Memory 2](screenshots/07_short-term_memory-2.png) |

| RAG + Memory + Calc (`08_RAG_agent_memory_and_cal.png`) | RAG Search (`09_RAG_Search_Tool.png`) |
| :---: | :---: |
| ![RAG Agent](screenshots/08_RAG_agent_memory_and_cal.png) | ![RAG Search](screenshots/09_RAG_Search_Tool.png) |

| Google Calendar (`10_Google_Calender.png`) | |
| :---: | :---: |
| ![Google Calendar](screenshots/10_Google_Calender.png) | |

---

## 5. Observations

- **Tool selection was mostly reliable for clear requests.** With short, specific tool docstrings, `llama3.2:3b` picked the correct tool and arguments for direct queries (e.g. `calculator` with `{'expression': '8*4'}` → 32, `get_todays_schedule` with `{}`), and the printed `[TOOL SELECTED]` / `[TOOL ARGUMENTS]` / `[TOOL RESULT]` trace made each decision easy to verify.
- **The final answer can contradict the tool result.** In Part D the calendar tool correctly added *LLM and Gen AI Exam* on **2026-12-03** (visible in Google Calendar), but the agent's reply told the user it was added for "tomorrow, 2026-12-04". A 3B model can misreport a correct tool output, so tool results should be shown to the user or checked against the real system rather than trusting the summary alone.
- **Memory needed a grounding filter.** Without `_is_grounded()`, the fact-extraction step sometimes "remembered" details from the prompt's own examples (such as the name *Alex*) or wrote facts like "not mentioned". Requiring each stored fact to share a word with the user's actual message stopped these from reaching `student_memory.db`; afterwards the agent correctly recalled "Your name is Yehara" and "You study AI" across turns and restarts.
- **Short-term vs. long-term memory have different jobs.** The rolling `chat_history[-10:]` window keeps the prompt small but forgets older turns, while SQLite keeps durable facts. Searching memory with a vague query (e.g. `'student'`) returns every stored fact, which is fine with a few facts but would need ranking as the database grows.
- **GUI automation is fragile.** Calculator and Notepad tools depend on window titles, focus and timing (`pygetwindow` / `pyautogui`); if a window opens slowly or loses focus, keystrokes go to the wrong place. API-based tools (Google Calendar) were far more predictable than screen automation.
- **Practical setup issues.** Google OAuth needed `credentials.json` + `token.json` (kept out of Git via `.gitignore`), and Calendar requests timed out on Windows over IPv6 until an IPv4 socket fallback (`_ensure_ipv4_socket`) was added. Part C reuses the Lab 05 `chroma_db`, so that index must be built first.
- **Safety.** Tools that create files or calendar events act on the real system, so in a real assistant these should require user confirmation before executing.

---

## 6. Learning Outcomes
- **Tool-Calling Agents:** Designing clear tool docstrings and safely dispatching LLM-generated arguments.
- **Stateful Memory:** Combining rolling short-term history, grounded SQLite long-term memory, and working memory.
- **Compound AI Systems:** Coordinating local LLMs (`llama3.2:3b`), vector search (`ChromaDB`), desktop automation (`pyautogui`), and external OAuth2 APIs (`Google Calendar`).
