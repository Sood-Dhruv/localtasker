# Voice-Controlled Local AI Agent

A fully local voice agent: speak a command → Whisper transcribes it → qwen3.5:4b detects intent → tools execute → results shown in UI.

---

## Project Structure

```
voice_agent/
├── app.py            # Flask server (entry point)
├── stt.py            # Speech-to-text (Whisper)
├── intent.py         # Intent detection (Ollama LLM)
├── tools.py          # Tool execution (file/code/summarize/chat)
├── requirements.txt  # Python dependencies
├── templates/
│   └── index.html    # Web UI
├── uploads/          # Temporary audio uploads (auto-created)
└── output/           # All generated files go here (sandboxed)
```

---

## Prerequisites

### 1. Python 3.9+
Make sure Python is installed.

### 2. Ollama + phi3:latest (3.8b)
```bash
# Install Ollama from https://ollama.com
# Then pull the model (you already have it):
ollama list   # should show phi3:latest

# Start Ollama server (keep this running):
ollama serve
```

### 3. FFmpeg (required by Whisper for .mp3 support)
```bash
# Windows (via winget):
winget install ffmpeg

# Or download from https://ffmpeg.org/download.html
# Add ffmpeg/bin to your PATH
```

---

## Installation

```bash
# Clone / navigate to project folder
cd voice_agent

# Create virtual environment (recommended)
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Whisper will auto-download the 'base' model (~145MB) on first run
```

---

## Running

```bash
# Terminal 1: Start Ollama
ollama serve

# Terminal 2: Start the Flask app
python app.py
```

Open your browser at: **http://localhost:5000**

---

## Usage

### Via Microphone
1. Click the 🎙 button
2. Speak your command
3. Click ⏹ to stop — processing begins automatically

### Via File Upload
1. Click "📂 Upload audio"
2. Select a .wav or .mp3 file

### Example Commands
| Say this | What happens |
|---|---|
| "Create a Python file called retry.py with a retry decorator" | Generates and saves `output/retry.py` |
| "Write a JavaScript function that debounces input" | Saves `output/debounce.js` |
| "Create a folder called utils" | Creates `output/utils/` |
| "Summarize this: [paste text]" | Returns a 2-4 sentence summary |
| "What is a decorator in Python?" | General chat response |
| "Create a tests folder and write pytest tests for a calculator" | Does both actions |

---

## Features

- **Local STT** — Whisper base model, no API needed
- **Local LLM** — qwen3.5:4b via Ollama, fully offline
- **4 intents** — write_code, create_file, summarize, chat
- **Multi-command** — handles multiple intents in one utterance
- **Confirmation** — asks before creating files (toggle in UI)
- **Memory** — last 20 conversation turns sent as context
- **Session history** — click any past command to replay it
- **Sandboxed output** — all files written to `output/` only, path traversal blocked

---

## Supported Audio Formats
`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot connect to Ollama` | Run `ollama serve` in a separate terminal |
| `No module named 'whisper'` | Run `pip install openai-whisper` |
| Mic not working in browser | Use Chrome/Edge; allow microphone permission |
| FFmpeg not found | Install FFmpeg and add to PATH (needed for .mp3) |
| Slow on first run | Whisper downloads model (~145MB) once — subsequent runs are fast |


## Git repo 
https://github.com/Sood-Dhruv/localtasker.git

## article
https://dev.to/dhruvsood_565/building-a-voice-controlled-local-ai-agent-end-to-end-3k2i   