import os
import glob
import platform
import subprocess
import time
from datetime import datetime
import psutil
import pyautogui
import pygetwindow as gw
from pygetwindow import PyGetWindowException
from pydantic import ValidationError
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

llm = ChatOllama(model="llama3.2:3b", temperature=0)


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
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator, type a maths expression into it and return the answer.
    Use it for any calculation, for example "25*4" or "(10+5)/3"."""
    expression = expression.replace("×", "*").replace("÷", "/").replace(" ", "")

    # allow maths characters only
    if not expression or not all(ch in "0123456789+-*/()." for ch in expression):
        return "I can only calculate numbers with + - * / and brackets."

    print("\n[EXECUTING] Opening Windows Calculator...")
    subprocess.Popen("calc.exe")
    time.sleep(2)
    focus_window("Calculator")
    pyautogui.write(expression, interval=0.1)
    pyautogui.press("enter")
    return str(eval(expression))


@tool
def get_date_time() -> str:
    """Get the current date and time. Use it when the user asks what the date, day or time is."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and type the given text into it."""
    print("\n[EXECUTING] Opening Notepad...")
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    focus_window("Notepad")
    pyautogui.write(text, interval=0.05)
    return "Opened Notepad and wrote: " + text


@tool
def search_files(folder: str, pattern: str) -> str:
    """Search a folder and its subfolders for files by name or extension.
    pattern can be an extension like "pdf" or a name like "report"."""
    if not os.path.isdir(folder):
        return "Folder not found: " + folder

    extensions = ["pdf", "txt", "doc", "docx", "xlsx", "pptx", "csv", "py", "png", "jpg", "md", "json"]
    if "*" not in pattern:
        if pattern.startswith("."):
            pattern = "*" + pattern
        elif pattern.lower() in extensions:
            pattern = "*." + pattern
        else:
            pattern = "*" + pattern + "*"

    matches = glob.glob(os.path.join(folder, "**", pattern), recursive=True)
    if not matches:
        return f"No files matching {pattern} in {folder}"
    # limit output to 10 files
    return f"Total: {len(matches)} file(s)\n" + "\n".join(matches[:10])


@tool
def create_file(folder: str, file_name: str, content: str) -> str:
    """Create a new text file in a folder and write the given content into it."""
    if not os.path.isdir(folder):
        return "Folder not found: " + folder
    path = os.path.join(folder, file_name)
    if os.path.exists(path):
        return path + " already exists, so I didn't overwrite it."
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return "Created " + path


@tool
def get_system_info() -> str:
    """Get this computer's specifications: operating system, processor and memory (RAM)."""
    memory = psutil.virtual_memory()
    return (f"Operating system: {platform.system()} {platform.release()} (version {platform.version()})\n"
            f"Processor: {platform.processor()}\n"
            f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical\n"
            f"Memory: {memory.total / 1024**3:.1f} GB total, {memory.available / 1024**3:.1f} GB free")


tools = [open_calculator, get_date_time, open_notepad, search_files, create_file, get_system_info]
llm_with_tools = llm.bind_tools(tools)
tools_by_name = {t.name: t for t in tools}

system_prompt = """You are a helpful assistant on a Windows computer. You have these tools:
- open_calculator: any calculation
- get_date_time: today's date or the time
- open_notepad: open Notepad and write text
- search_files: find files in a folder
- create_file: make a new text file
- get_system_info: this computer's specifications
Always use a tool when one fits the request. Copy Windows paths exactly as the user wrote them.
After a tool answers, reply to the user in one or two short sentences.
If the tool result has a number in it, use that exact number."""

print("Multi-tool agent ready. Type exit to stop.")

while True:
    user_input = input("\nYou: ")
    if user_input.lower() == "exit":
        break

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_input)]
    response = llm_with_tools.invoke(messages)

    if response.tool_calls:
        messages.append(response)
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

            print("[TOOL RESULT]", result)
            messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))

        # final reply without tools
        response = llm.invoke(messages)

    print("\nAgent:", response.content)
