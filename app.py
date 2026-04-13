from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import json
import traceback

from stt import transcribe_audio
from intent import detect_intent
from tools import execute_intent

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "output"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# In-memory chat history (bonus: memory)
chat_history = []


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/transcribe", methods=["POST"])
def transcribe():
    """Step 1: Receive audio and transcribe it to text."""
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files["audio"]
        if audio_file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        # Save uploaded file
        ext = os.path.splitext(audio_file.filename)[-1].lower() or ".wav"
        save_path = os.path.join(UPLOAD_FOLDER, f"input{ext}")
        audio_file.save(save_path)

        # Transcribe
        text = transcribe_audio(save_path)
        return jsonify({"transcript": text})

    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/process", methods=["POST"])
def process():
    """Step 2+3+4: Detect intent and execute tools."""
    try:
        data = request.get_json()
        transcript = data.get("transcript", "").strip()
        confirmed = data.get("confirmed", False)  # for confirmation flow

        if not transcript:
            return jsonify({"error": "No transcript provided"}), 400

        # Detect intent via LLM
        intent_result = detect_intent(transcript, chat_history)

        # Execute tools
        exec_result = execute_intent(intent_result, transcript, confirmed=confirmed)

        # Save to history
        chat_history.append({
            "role": "user",
            "content": transcript
        })
        chat_history.append({
            "role": "assistant",
            "content": exec_result.get("output", "")
        })

        # Trim history to last 20 turns
        if len(chat_history) > 40:
            chat_history[:] = chat_history[-40:]

        return jsonify({
            "transcript": transcript,
            "intents": intent_result.get("intents", []),
            "filename": intent_result.get("filename"),
            "action": exec_result.get("action"),
            "output": exec_result.get("output"),
            "needs_confirmation": exec_result.get("needs_confirmation", False),
            "pending_intent": intent_result if exec_result.get("needs_confirmation") else None,
            "error": exec_result.get("error")
        })

    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/history", methods=["GET"])
def get_history():
    """Return chat history."""
    return jsonify({"history": chat_history})


@app.route("/history/clear", methods=["POST"])
def clear_history():
    """Clear chat history."""
    chat_history.clear()
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    print("=" * 50)
    print(" Voice AI Agent starting...")
    print(" Open http://localhost:5000 in your browser")
    print("=" * 50)
    app.run(debug=True, port=5000)
