"""
Speech-to-Text Module (Faster-Whisper)

- Much faster than openai-whisper
- Works well on CPU
- No heavy PyTorch dependency issues
"""

from faster_whisper import WhisperModel
import os

print("[STT] Loading Faster-Whisper model...")

# You can change to "small" for better accuracy
_model = WhisperModel("base", device="cpu", compute_type="int8")  # int8 = faster CPU

print("[STT] Faster-Whisper model loaded.")


def transcribe_audio(file_path: str) -> str:
    """
    Transcribe audio using Faster-Whisper
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    ext = os.path.splitext(file_path)[-1].lower()
    if ext not in (".wav", ".mp3", ".m4a", ".ogg", ".flac"):
        raise ValueError(f"Unsupported audio format: {ext}")

    print(f"[STT] Transcribing: {file_path}")

    segments, info = _model.transcribe(file_path, beam_size=5, vad_filter=True)

    text = ""
    for segment in segments:
        text += segment.text + " "

    text = text.strip()

    print(f"[STT] Result: {text}")
    return text