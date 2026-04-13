"""
Intent Detection Module
Uses local LLM via Ollama (qwen3.5:4b) to parse user intent from transcribed text.

Supported intents:
  - create_file    : Create an empty file or folder
  - write_code     : Generate code and save to a file
  - summarize      : Summarize provided text
  - chat           : General conversation / Q&A

Bonus: supports multiple intents in one command
e.g. "Create a folder and write a test file" → [create_file, write_code]
"""

import json
import re
import requests
from typing import Optional

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "phi3:latest"

SYSTEM_PROMPT = """You are an intent classifier for a voice-controlled AI agent.
Analyze the user's message and respond ONLY with a valid JSON object — no explanation, no markdown, no backticks.

The JSON must follow this exact schema:
{
  "intents": ["<intent1>", "<intent2>"],
  "filename": "<filename or null>",
  "folder": "<folder name or null>",
  "language": "<programming language or null>",
  "description": "<what to generate or summarize>",
  "text_to_summarize": "<text to summarize, or null>"
}

Valid intents (can combine multiple):
- "write_code"   : user wants code generated and saved
- "create_file"  : user wants a file or folder created
- "summarize"    : user wants text summarized
- "chat"         : general question or conversation

Rules:
- Always output pure JSON only. No prose before or after.
- If user says "create a Python file with X", intents = ["write_code", "create_file"]
- If no filename is mentioned, invent a sensible one (e.g. "main.py", "utils.py")
- filename must be a plain filename like "retry.py", never a path
- folder is only set if user explicitly says "create a folder named X"
- language defaults to "python" if not specified for code tasks
- For chat/summarize with no file action, filename = null
"""


def detect_intent(transcript: str, history: list = None) -> dict:
    """
    Detect intents from transcribed text using the local LLM.

    Args:
        transcript: The transcribed user speech
        history: Optional list of previous chat turns for context

    Returns:
        dict with keys: intents, filename, folder, language, description, text_to_summarize
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Include recent history for context (last 6 turns max)
    if history:
        for turn in history[-6:]:
            messages.append(turn)

    messages.append({"role": "user", "content": transcript})

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,   # Low temp = consistent JSON output
            "top_p": 0.9,
            "num_predict": 64,
            "num_ctx": 512
        }
    }

    # Disable thinking mode for speed (intent detection doesn't need CoT)
    # qwen3.5 supports /no_think directive in message
    payload["messages"][-1]["content"] = "/no_think\n" + transcript

    try:
        print(f"[Intent] Sending to Ollama: {transcript[:80]}...")
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()

        raw = response.json()
        content = raw["message"]["content"].strip()
        print(f"[Intent] Raw LLM response: {content[:200]}")

        # Strip any accidental markdown fences
        content = re.sub(r"```(?:json)?", "", content).strip().rstrip("`").strip()

        # Extract JSON object if wrapped in prose
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            content = match.group(0)

        result = json.loads(content)

        # Normalise: ensure intents is always a list
        if isinstance(result.get("intents"), str):
            result["intents"] = [result["intents"]]
        if not result.get("intents"):
            result["intents"] = ["chat"]

        print(f"[Intent] Parsed: {result}")
        return result

    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Cannot connect to Ollama. Make sure Ollama is running: `ollama serve`"
        )
    except json.JSONDecodeError as e:
        print(f"[Intent] JSON parse failed: {e}. Falling back to chat.")
        return {
            "intents": ["chat"],
            "filename": None,
            "folder": None,
            "language": "python",
            "description": transcript,
            "text_to_summarize": None
        }
    except Exception as e:
        print(f"[Intent] Unexpected error: {e}")
        raise
