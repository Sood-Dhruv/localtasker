"""
Tool Execution Module
Performs actions based on detected intents.

Supported actions:
  - write_code   : Generate code via LLM, save to output/
  - create_file  : Create file or folder in output/
  - summarize    : Summarize text via LLM
  - chat         : Return conversational LLM response

Security: All file operations are strictly sandboxed to the output/ directory.
Path traversal attempts (e.g. "../../etc") are blocked.
"""

import os
import re
import json
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
OUTPUT_DIR = os.path.abspath("output")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_output_path(filename: str) -> str:
    """
    Resolve a filename to an absolute path inside OUTPUT_DIR.
    Raises ValueError if the path would escape the output directory.
    """
    # Strip any leading slashes or path components
    filename = os.path.basename(filename.replace("\\", "/").split("/")[-1])
    full_path = os.path.abspath(os.path.join(OUTPUT_DIR, filename))
    if not full_path.startswith(OUTPUT_DIR):
        raise ValueError(f"Path traversal detected: {filename}")
    return full_path


def _safe_output_folder(folder: str) -> str:
    """Resolve a folder name to a path inside OUTPUT_DIR."""
    # Allow one level of subdirectory only
    folder = folder.strip("/\\").replace("..", "")
    full_path = os.path.abspath(os.path.join(OUTPUT_DIR, folder))
    if not full_path.startswith(OUTPUT_DIR):
        raise ValueError(f"Path traversal detected: {folder}")
    return full_path


def _call_ollama(system: str, user: str, think: bool = True) -> str:
    """Call Ollama and return the assistant response text."""
    prefix = "" if think else "/no_think\n"
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prefix + user}
        ],
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 1024
        }
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def _extract_code(text: str) -> str:
    """Extract code block from LLM response (strips markdown fences)."""
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # If no fence found, return as-is (LLM gave raw code)
    return text.strip()


# ---------------------------------------------------------------------------
# Individual tool handlers
# ---------------------------------------------------------------------------

def _tool_write_code(intent: dict, transcript: str) -> dict:
    """Generate code and save it to output/."""
    filename = intent.get("filename") or "generated_code.py"
    language = intent.get("language") or "python"
    description = intent.get("description") or transcript

    system = f"""You are an expert {language} developer.
Write clean, well-commented {language} code based on the user's request.
Respond with ONLY the code inside a single code block (```{language} ... ```).
No explanations before or after the code block."""

    print(f"[Tool] Generating {language} code for: {description}")
    raw = _call_ollama(system, description, think=True)
    code = _extract_code(raw)

    file_path = _safe_output_path(filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(code)

    lines = code.count("\n") + 1
    return {
        "action": f"Created output/{filename} ({lines} lines of {language} code)",
        "output": code,
        "error": None
    }


def _tool_create_file(intent: dict) -> dict:
    """Create an empty file or folder inside output/."""
    folder = intent.get("folder")
    filename = intent.get("filename")

    created = []

    if folder:
        folder_path = _safe_output_folder(folder)
        os.makedirs(folder_path, exist_ok=True)
        created.append(f"output/{folder}/")

    if filename and "write_code" not in intent.get("intents", []):
        # Only create empty file if write_code isn't also handling it
        file_path = _safe_output_path(filename)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if not os.path.exists(file_path):
            open(file_path, "w").close()
        created.append(f"output/{filename}")

    if not created:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        created.append("output/ (ensured)")

    return {
        "action": "Created: " + ", ".join(created),
        "output": "\n".join(created),
        "error": None
    }


def _tool_summarize(intent: dict, transcript: str) -> dict:
    """Summarize provided text using the LLM."""
    text = intent.get("text_to_summarize") or transcript

    system = """You are a concise summarizer.
Summarize the given text in 2-4 sentences. Be factual and clear.
Do not add opinions or padding."""

    print(f"[Tool] Summarizing text ({len(text)} chars)")
    summary = _call_ollama(system, f"Summarize this:\n\n{text}", think=False)

    return {
        "action": "Text summarized",
        "output": summary,
        "error": None
    }


def _tool_chat(transcript: str, history: list = None) -> dict:
    """General conversational response."""
    system = """You are a helpful, concise AI assistant integrated into a voice agent.
Answer questions clearly and helpfully. Keep responses reasonably short."""

    print(f"[Tool] Chat: {transcript[:80]}")
    response = _call_ollama(system, transcript, think=False)

    return {
        "action": "General chat response",
        "output": response,
        "error": None
    }


# ---------------------------------------------------------------------------
# Main dispatcher
# ---------------------------------------------------------------------------

def execute_intent(intent_result: dict, transcript: str, confirmed: bool = False) -> dict:
    """
    Execute the appropriate tool(s) based on detected intents.

    Args:
        intent_result : Parsed intent dict from detect_intent()
        transcript    : Original transcribed text
        confirmed     : Whether user has confirmed a file action

    Returns:
        dict with keys: action, output, error, needs_confirmation
    """
    intents = intent_result.get("intents", ["chat"])
    has_file_action = any(i in intents for i in ("write_code", "create_file"))

    # Bonus: Confirmation before file actions
    if has_file_action and not confirmed:
        filename = intent_result.get("filename", "file")
        folder = intent_result.get("folder")
        target = f"output/{folder}/" if folder else f"output/{filename}"
        return {
            "action": None,
            "output": None,
            "error": None,
            "needs_confirmation": True,
            "confirmation_message": f"This will create {target}. Confirm?"
        }

    results = []
    combined_output = []
    combined_actions = []

    # Execute multiple intents (bonus: multi-command)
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
            results.append({"action": f"Error in {intent}", "output": "", "error": str(e)})

    errors = [r["error"] for r in results if r.get("error")]

    return {
        "action": " | ".join(combined_actions) if combined_actions else "No action",
        "output": "\n\n".join(combined_output),
        "error": "; ".join(errors) if errors else None,
        "needs_confirmation": False
    }
