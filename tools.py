"""
Tool Execution Module
Performs actions based on detected intents.
"""

import os
import re
import json
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "phi3:latest"
OUTPUT_DIR = os.path.abspath("output")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_output_path(filename: str) -> str:
    filename = os.path.basename(filename.replace("\\", "/").split("/")[-1])
    full_path = os.path.abspath(os.path.join(OUTPUT_DIR, filename))
    if not full_path.startswith(OUTPUT_DIR):
        raise ValueError(f"Path traversal detected: {filename}")
    return full_path


def _safe_output_folder(folder: str) -> str:
    folder = folder.strip("/\\").replace("..", "")
    full_path = os.path.abspath(os.path.join(OUTPUT_DIR, folder))
    if not full_path.startswith(OUTPUT_DIR):
        raise ValueError(f"Path traversal detected: {folder}")
    return full_path


# 🔥 FIXED STREAMING FUNCTION
def _call_ollama(system: str, user: str, think: bool = True) -> str:
    prefix = "" if think else "/no_think\n"

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prefix + user}
        ],
        "stream": True,
        "options": {
            "temperature": 0.0,
            "num_predict": 256,
            "num_ctx": 512
        }
    }

    response = requests.post(OLLAMA_URL, json=payload, stream=True)
    response.raise_for_status()

    full_text = ""

    for line in response.iter_lines():
        if line:
            try:
                chunk = json.loads(line.decode("utf-8"))
                token = chunk.get("message", {}).get("content", "")

                # 🔥 Live streaming in terminal
                print(token, end="", flush=True)

                full_text += token

            except json.JSONDecodeError:
                continue

    print()  # newline after streaming
    return full_text.strip()


def _extract_code(text: str) -> str:
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def _tool_write_code(intent: dict, transcript: str) -> dict:
    filename = intent.get("filename") or "generated_code.py"
    language = intent.get("language") or "python"
    description = intent.get("description") or transcript

    system = f"""You are an expert {language} developer.
Write clean, well-commented {language} code based on the user's request.
Respond with ONLY the code inside a single code block (```{language} ... ```).
No explanations before or after the code block."""

    print(f"[Tool] Generating {language} code...")

    raw = _call_ollama(system, description, think=True)
    code = _extract_code(raw)

    file_path = _safe_output_path(filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(code)

    return {
        "action": f"Created output/{filename}",
        "output": code,
        "error": None
    }


def _tool_create_file(intent: dict) -> dict:
    folder = intent.get("folder")
    filename = intent.get("filename")

    created = []

    if folder:
        folder_path = _safe_output_folder(folder)
        os.makedirs(folder_path, exist_ok=True)
        created.append(f"output/{folder}/")

    if filename and "write_code" not in intent.get("intents", []):
        file_path = _safe_output_path(filename)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        if not os.path.exists(file_path):
            open(file_path, "w").close()

        created.append(f"output/{filename}")

    if not created:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        created.append("output/")

    return {
        "action": "Created: " + ", ".join(created),
        "output": "\n".join(created),
        "error": None
    }


def _tool_summarize(intent: dict, transcript: str) -> dict:
    text = intent.get("text_to_summarize") or transcript

    system = """You are a concise summarizer.
Summarize the given text in 2-4 sentences. Be factual and clear."""

    print("[Tool] Summarizing...")

    summary = _call_ollama(system, text, think=False)

    return {
        "action": "Text summarized",
        "output": summary,
        "error": None
    }


def _tool_chat(transcript: str) -> dict:
    system = """You are a helpful AI assistant. Keep answers concise."""

    print("[Tool] Chat response...")

    response = _call_ollama(system, transcript, think=False)

    return {
        "action": "Chat response",
        "output": response,
        "error": None
    }


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def execute_intent(intent_result: dict, transcript: str, confirmed: bool = False) -> dict:
    intents = intent_result.get("intents", ["chat"])
    has_file_action = any(i in intents for i in ("write_code", "create_file"))

    if has_file_action and not confirmed:
        filename = intent_result.get("filename", "file")
        return {
            "action": None,
            "output": None,
            "error": None,
            "needs_confirmation": True,
            "confirmation_message": f"This will create output/{filename}. Confirm?"
        }

    results = []
    combined_output = []
    combined_actions = []

    for intent in intents:
        try:
            if intent == "write_code":
                r = _tool_write_code(intent_result, transcript)
            elif intent == "create_file":
                r = _tool_create_file(intent_result)
            elif intent == "summarize":
                r = _tool_summarize(intent_result, transcript)
            else:
                r = _tool_chat(transcript)

            results.append(r)

            if r.get("action"):
                combined_actions.append(r["action"])
            if r.get("output"):
                combined_output.append(r["output"])

        except Exception as e:
            results.append({
                "action": f"Error in {intent}",
                "output": "",
                "error": str(e)
            })

    errors = [r["error"] for r in results if r.get("error")]

    return {
        "action": " | ".join(combined_actions),
        "output": "\n\n".join(combined_output),
        "error": "; ".join(errors) if errors else None,
        "needs_confirmation": False
    }