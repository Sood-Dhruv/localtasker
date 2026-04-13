"""
Intent Detection Module
Uses local LLM via Ollama (phi3:latest) + rule-based overrides
"""

import json
import re
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "phi3:latest"


# 🔥 STRONG SYSTEM PROMPT
SYSTEM_PROMPT = """You are an intent classifier for a voice-controlled AI agent.

Your job is to convert user input into STRICT JSON.

Return ONLY valid JSON. No explanation.

Schema:
{
  "intents": ["write_code", "create_file", "summarize", "chat"],
  "filename": "string or null",
  "folder": "string or null",
  "language": "string or null",
  "description": "string",
  "text_to_summarize": "string or null"
}

Rules:
- If user mentions creating or writing code → include "write_code"
- If user mentions a filename (like hello.py) → set filename
- If file creation is implied → include "create_file"
- NEVER default to "chat" if code/file intent exists
- If ".py", ".js", etc. appears → assume code task
- language defaults to "python" if not specified
- description should summarize what code should do
- Output MUST be valid JSON only

Example:

Input: "create a python file hello.py that prints hello world"
Output:
{
  "intents": ["write_code", "create_file"],
  "filename": "hello.py",
  "folder": null,
  "language": "python",
  "description": "print hello world",
  "text_to_summarize": null
}
"""


def detect_intent(transcript: str, history: list = None) -> dict:
    """
    Detect intents from transcribed text using LLM + rules
    """

    # ------------------------------------------------------------------
    # 🔧 Preprocessing (fix STT issues)
    # ------------------------------------------------------------------
    text = transcript.lower()
    text = text.replace(" dot ", ".")
    text = text.replace("www.", "")
    text = text.replace("file called", "")

    # ------------------------------------------------------------------
    # 🤖 LLM CALL
    # ------------------------------------------------------------------
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": text})

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 64,
            "num_ctx": 512
        }
    }

    try:
        print(f"[Intent] Sending: {text}")

        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()

        raw = response.json()
        content = raw["message"]["content"].strip()

        print(f"[Intent] Raw: {content}")

        # Clean JSON
        content = re.sub(r"```(?:json)?", "", content).strip().rstrip("`").strip()

        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            content = match.group(0)

        result = json.loads(content)

    except Exception as e:
        print(f"[Intent] ERROR: {e}")
        result = {}

    # ------------------------------------------------------------------
    # 🔥 RULE-BASED OVERRIDE (CRITICAL)
    # ------------------------------------------------------------------
    if ".py" in text or "create" in text or "write code" in text:
        result["intents"] = ["write_code", "create_file"]

        # Extract filename
        match = re.search(r'(\w+\.py)', text)
        if match:
            result["filename"] = match.group(1)
        else:
            result["filename"] = result.get("filename") or "generated.py"

        result["language"] = "python"
        result["description"] = text

    # ------------------------------------------------------------------
    # 🛡️ Safety fallback
    # ------------------------------------------------------------------
    if not result.get("intents"):
        result["intents"] = ["chat"]

    if isinstance(result.get("intents"), str):
        result["intents"] = [result["intents"]]

    # Ensure all keys exist
    result.setdefault("filename", None)
    result.setdefault("folder", None)
    result.setdefault("language", "python")
    result.setdefault("description", text)
    result.setdefault("text_to_summarize", None)

    print(f"[Intent] FINAL: {result}")

    return result