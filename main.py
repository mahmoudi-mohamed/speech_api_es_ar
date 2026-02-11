from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from piper import PiperVoice
import wave
import base64
import tempfile
import os
from huggingface_hub import hf_hub_download

app = FastAPI(title="Spanish (Argentina) TTS API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Hugging Face model details
HF_MODEL_REPO = "csukuangfj/vits-piper-es_AR-daniela-high"
ONNX_FILE = "es_AR-daniela-high.onnx"
JSON_FILE = "es_AR-daniela-high.onnx.json"

# Download model files from Hugging Face
print(f"Downloading model {ONNX_FILE} from {HF_MODEL_REPO}...")
onnx_model_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=ONNX_FILE)
print(f"Downloading config {JSON_FILE} from {HF_MODEL_REPO}...")
json_config_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=JSON_FILE)

# تحميل الموديل
voice = PiperVoice.load(onnx_model_path, json_config_path)

class TextRequest(BaseModel):
    text: str

@app.post("/tts")
def text_to_speech(request: TextRequest):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav_file:
        wav_file_path = tmp_wav_file.name
        with wave.open(wav_file_path, "wb") as wav_file:
            voice.synthesize_wav(request.text, wav_file)

        with open(wav_file_path, "rb") as f:
            audio_bytes = f.read()

    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
    return {"audio_base64": audio_b64}

@app.get("/")
def root():
    return {"message": "Arabic TTS API is running!"}
