"""Lab 06 Part D: Full Agent with Memory, Lab 5 RAG, and Google Calendar."""

import os
import re
import socket
import sqlite3
import subprocess
import time
from datetime import datetime, timedelta
import chromadb
import ollama
import pyautogui
import pygetwindow as gw
from pygetwindow import PyGetWindowException
from pydantic import ValidationError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# larger context for RAG chunks
llm = ChatOllama(model="llama3.2:3b", temperature=0, num_ctx=4096)

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "student_memory.db")
conn = sqlite3.connect(DB_PATH)
conn.execute("""CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact TEXT NOT NULL,
    saved_at TEXT NOT NULL
)""")
conn.commit()


def save_memory(fact):
    found = conn.execute("SELECT id FROM memories WHERE lower(fact) = lower(?)", (fact,)).fetchone()
    if found:
        return False
    conn.execute("INSERT INTO memories (fact, saved_at) VALUES (?, ?)",
                 (fact, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    return True


extract_prompt = """You read one message from a student and pick out facts about them worth remembering,
like their name, degree, university, year, modules, goals or preferences.
Write each fact on its own line, starting with "- The user".
A question is not a fact. Never answer the message. If there are no facts, reply with NONE.

Message: My name is Alex and I study Software Engineering at NSBM
Facts:
- The user's name is Alex.
- The user studies Software Engineering at NSBM.

Message: What is my name?
Facts:
NONE

Message: What is 15 * 12?
Facts:
NONE

Message: I'm in my third year and my favourite module is AI
Facts:
- The user is in their third year.
- The user's favourite module is AI.

Message: What do I study?
Facts:
NONE"""


TEMPLATE_WORDS = {
    "the", "user", "users", "is", "are", "was", "were", "am", "in", "at", "on", "to", "of",
    "and", "or", "a", "an", "their", "they", "name", "studies", "studying", "study", "favourite",
    "module", "course", "degree", "year", "university", "goal", "goals", "likes", "loves", "prefers",
}


def _is_grounded(fact, user_input):
    low = fact.lower()
    if any(bad in low for bad in ("not mentioned", "not provided", "unknown", "no information")):
        return False
    user_tokens = set(re.findall(r"[a-z0-9]+", user_input.lower()))
    fact_tokens = [w for w in re.findall(r"[a-z0-9]+", low) if len(w) >= 2 and w not in TEMPLATE_WORDS]
    # require at least one specific word from the user's message so prompt examples like "Alex" don't leak
    return bool(fact_tokens) and any(w in user_tokens for w in fact_tokens)


def extract_memories(user_input):
    reply = llm.invoke([SystemMessage(content=extract_prompt),
                        HumanMessage(content="Message: " + user_input + "\nFacts:")])
    facts = []
    for line in reply.content.splitlines():
        fact = line.strip().lstrip("-* ").strip()
        # ignore non-fact lines and prompt hallucinations
        if fact.lower().startswith("the user") and _is_grounded(fact, user_input):
            facts.append(fact)
    return facts


def focus_window(title):
    windows = gw.getWindowsWithTitle(title)
    if windows:
        try:
            windows[0].activate()
        except PyGetWindowException:
            # ignore false activate error
            pass
        time.sleep(1)


@tool
def calculator(expression: str) -> str:
    """Open Windows Calculator, enter a maths expression and return the answer, for example "25*4" or "(10+5)/3"."""
    expression = expression.replace("×", "*").replace("÷", "/").replace(" ", "")
    # allow maths characters only
    if not expression or not all(ch in "0123456789+-*/()." for ch in expression):
        return "I can only calculate numbers with + - * / and brackets."
    try:
        answer = str(eval(expression))
    except (SyntaxError, ZeroDivisionError):
        return "That expression can't be calculated: " + expression

    print("\n[EXECUTING] Opening Windows Calculator...")
    subprocess.Popen("calc.exe")
    time.sleep(2)
    focus_window("Calculator")
    try:
        pyautogui.write(expression, interval=0.1)
        pyautogui.press("enter")
    except Exception:
        pass
    return answer


STOP_WORDS = ["what", "who", "which", "where", "how", "the", "are", "does", "you", "your",
              "about", "know", "remember", "tell", "and", "user", "user's"]


@tool
def search_student_memory(query: str) -> str:
    """Search the long-term memory for facts the student told you before,
    like their name, degree, modules or goals. Use it when the student asks about themselves."""
    words = [w.strip("?.,!").lower() for w in query.split()]
    words = [w for w in words if len(w) > 2 and w not in STOP_WORDS]

    rows = []
    if words:
        sql = "SELECT fact FROM memories WHERE " + " OR ".join(["lower(fact) LIKE ?"] * len(words))
        rows = conn.execute(sql + " ORDER BY id DESC", ["%" + w + "%" for w in words]).fetchall()

    if not rows:
        # fallback to recent memories
        rows = conn.execute("SELECT fact FROM memories ORDER BY id DESC LIMIT 20").fetchall()

    if not rows:
        return "No matching memories found."
    return "\n".join(row[0] for row in rows)


chroma_client = chromadb.PersistentClient(path=os.path.join(HERE, "..", "Lab-05-RAG-Pipeline", "chroma_db"))
guide_collection = chroma_client.get_collection(name="university_docs")


@tool
def search_university_knowledge(query: str) -> str:
    """Search the university handbooks, coursework briefs, and lab sheets. Use it for any question
    about degree programmes, modules, credits, grades, GPA, deadlines, or rules."""
    print(f"\n[EXECUTING] Searching university knowledge for: '{query}'...")
    # must match Lab 5 embedding model
    response = ollama.embed(model="qwen3-embedding:0.6b", input=query)
    results = guide_collection.query(query_embeddings=[response["embeddings"][0]], n_results=5)

    found = []
    for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
        found.append(f"Source: {metadata.get('source', 'unknown')} (page {metadata.get('page', '?')})\n{document}")
    return "\n\n".join(found)


SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
TIMEZONE = "Asia/Colombo"
_calendar = None


def _ensure_ipv4_socket():
    # force IPv4 so Google API calls don't stall on broken Windows IPv6 routing
    if getattr(socket, "_ipv4_patched", False):
        return
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _ipv4_getaddrinfo
    socket._ipv4_patched = True


def _find_credentials_file():
    creds_path = os.path.join(HERE, "credentials.json")
    if os.path.exists(creds_path):
        return creds_path
    for name in os.listdir(HERE):
        if name.startswith("client_secret") and name.endswith(".json"):
            return os.path.join(HERE, name)
    raise FileNotFoundError("credentials.json not found in " + HERE)


def get_calendar_service():
    global _calendar
    if _calendar is not None:
        return _calendar
    _ensure_ipv4_socket()
    creds = None
    token_file = os.path.join(HERE, "token.json")
    if os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(_find_credentials_file(), SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_file, "w") as token:
            token.write(creds.to_json())
    _calendar = build("calendar", "v3", credentials=creds)
    return _calendar


@tool
def get_todays_schedule() -> str:
    """Get the events in the student's Google Calendar for today."""
    try:
        cal = get_calendar_service()
        start = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        # use Sri Lanka timezone
        events = cal.events().list(calendarId="primary", timeMin=start.isoformat(), timeMax=end.isoformat(),
                                   singleEvents=True, orderBy="startTime", timeZone=TIMEZONE).execute().get("items", [])
    except FileNotFoundError:
        return "Google Calendar isn't connected yet: download your OAuth credentials.json into Lab-06-AI-Agents/."
    except Exception as e:
        return f"Could not read Google Calendar: {e}"

    if not events:
        return "No events in the calendar today."

    lines = []
    for event in events:
        if "dateTime" in event["start"]:
            when = event["start"]["dateTime"][11:16] + " - " + event["end"]["dateTime"][11:16]
        else:
            when = "All day"
        lines.append(when + "  " + event.get("summary", "(no title)"))
    return "Today's events:\n" + "\n".join(lines)


@tool
def create_calendar_event(summary: str, date: str, start_time: str, end_time: str) -> str:
    """Add a new event to the student's Google Calendar.
    date is YYYY-MM-DD, start_time and end_time are 24-hour HH:MM, for example 14:00."""
    try:
        start = datetime.strptime(date + " " + start_time, "%Y-%m-%d %H:%M")
        end = datetime.strptime(date + " " + end_time, "%Y-%m-%d %H:%M")
    except ValueError:
        return "Use the date as YYYY-MM-DD and the times as HH:MM, for example 2026-11-27 and 14:00."
    if end <= start:
        return "The end time has to be after the start time."

    event = {
        "summary": summary,
        "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE},
        "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE},
    }
    try:
        get_calendar_service().events().insert(calendarId="primary", body=event).execute()
    except FileNotFoundError:
        return "Google Calendar isn't connected yet: download your OAuth credentials.json into Lab-06-AI-Agents/."
    except Exception as e:
        return f"Could not add event to Google Calendar: {e}"
    return f"Added '{summary}' to Google Calendar on {date} from {start_time} to {end_time}."


tools = [calculator, search_student_memory, search_university_knowledge, get_todays_schedule, create_calendar_event]
llm_with_tools = llm.bind_tools(tools)
tools_by_name = {t.name: t for t in tools}

today = datetime.now().strftime("%A, %d %B %Y (%Y-%m-%d)")

system_prompt = f"""You are a friendly student assistant at NSBM. Today is {today}. You have five tools:
- calculator: any maths calculation
- search_student_memory: search the facts the student told you before (name, degree, modules, goals)
- search_university_knowledge: search the university handbooks and coursework documents (programmes, modules, credits, grades, rules)
- get_todays_schedule: the student's Google Calendar events for today
- create_calendar_event: add an event to the student's Google Calendar (date YYYY-MM-DD, times HH:MM)
Use the calculator for any maths. Use search_student_memory when the student asks about themselves.
Use search_university_knowledge for any question about the university or the programme.
Use the calendar tools for anything about their schedule, events or reminders.
Never make up facts. Keep replies short."""

print("=" * 40)
print(" INTELLIGENT STUDENT AI AGENT")
print(" SHORT-TERM MEMORY")
print(" LONG-TERM SQLITE MEMORY")
print(" WORKING MEMORY")
print(" UNIVERSITY KNOWLEDGE (RAG)")
print(" GOOGLE CALENDAR")
print("=" * 40)
print("Type exit to stop.")

chat_history = []

while True:
    user_input = input("\nYou: ")
    if user_input.lower() == "exit":
        break

    new_facts = []
    for fact in extract_memories(user_input):
        if save_memory(fact):
            new_facts.append(fact)

    if new_facts:
        print("\n[NEW MEMORIES DETECTED]")
        for fact in new_facts:
            print("[SAVED]", fact)
    else:
        print("\n[MEMORY] No new information to save.")

    rows = conn.execute("SELECT fact FROM memories ORDER BY id DESC LIMIT 20").fetchall()
    memory_text = ""
    if rows:
        memory_text = "\n\nWhat you remember about this student:\n" + "\n".join("- " + row[0] for row in rows)

    messages = [SystemMessage(content=system_prompt + memory_text)] + chat_history + [HumanMessage(content=user_input)]
    response = llm_with_tools.invoke(messages)

    if response.tool_calls:
        results = []
        for tool_call in response.tool_calls:
            print("\n[TOOL SELECTED]", tool_call["name"])
            print("[TOOL ARGUMENTS]", tool_call["args"])

            selected = tools_by_name.get(tool_call["name"])
            if selected is None:
                result = "There is no tool called " + tool_call["name"]
            else:
                try:
                    result = selected.invoke(tool_call["args"])
                except ValidationError:
                    result = "The tool was called with the wrong arguments."

            if len(result) > 500:
                print("[TOOL RESULT]", result[:500] + "...")
            else:
                print("[TOOL RESULT]", result)
            results.append(tool_call["name"] + " " + str(tool_call["args"]) + " returned:\n" + result)

        # send tool results as plain text
        answer_prompt = ("You are a friendly student assistant at NSBM. Reply to the student using only "
                         "the information below. If a tool did something, tell them what it did. If a search "
                         "didn't find the answer, say you couldn't find it. Keep it short." + memory_text +
                         "\n\nResults of the tools you just used:\n" + "\n".join(results))
        response = llm.invoke([SystemMessage(content=answer_prompt)] + chat_history + [HumanMessage(content=user_input)])

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response.content))
    chat_history = chat_history[-10:]
    print("\n[SHORT-TERM MEMORY] Conversation updated.")

    print("\nAgent:", response.content)

conn.close()
