# VX Cine Player — Real AI Auto Dubbing Backend (FastAPI)
# Extracts real audio from uploaded video -> Transcribes dialogue -> Translates -> Generates real dubbed audio track.

import os
import tempfile
import subprocess
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import whisper
from deep_translator import GoogleTranslator
import edge_tts

app = FastAPI(title="VX Cine Player AI Dubbing Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Whisper speech recognition model once at startup
whisper_model = whisper.load_model("base")

VOICE_MAP = {
    "ml": "ml-IN-MidhunNeural",
    "ta": "ta-IN-ValluvarNeural",
    "hi": "hi-IN-MadhurNeural",
    "en": "en-US-GuyNeural",
    "te": "te-IN-MohanNeural",
    "es": "es-ES-AlvaroNeural",
}


@app.get("/")
def health_check():
    return {"status": "online", "service": "VX Cine Player AI Dubbing Backend"}


@app.post("/dub")
async def dub_video(
    video: UploadFile = File(...),
    target_lang: str = Form("ml"),
    target_lang_name: str = Form("Malayalam"),
):
    tmp_dir = tempfile.mkdtemp(prefix="vxdub_")
    input_video_path = os.path.join(tmp_dir, video.filename or "input.mp4")
    extracted_wav = os.path.join(tmp_dir, "extracted.wav")
    dubbed_mp3 = os.path.join(tmp_dir, "dubbed_output.mp3")

    try:
        # 1. Save uploaded video
        with open(input_video_path, "wb") as f:
            f.write(await video.read())

        # 2. Extract audio from video via FFmpeg
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", extracted_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 3. Transcribe real speech from the video
        result = whisper_model.transcribe(extracted_wav)
        transcript = (result.get("text") or "").strip()
        if not transcript:
            raise HTTPException(status_code=400, detail="No clear speech detected in video.")

        # 4. Translate dialogue to target language
        translated_text = GoogleTranslator(source="auto", target=target_lang).translate(transcript)

        # 5. Synthesize dubbed voice track
        voice_name = VOICE_MAP.get(target_lang, "ml-IN-MidhunNeural")
        communicate = edge_tts.Communicate(translated_text, voice_name)
        await communicate.save(dubbed_mp3)

        return FileResponse(
            dubbed_mp3,
            media_type="audio/mpeg",
            filename=f"dubbed_{target_lang}.mp3",
        )

    except subprocess.CalledProcessError:
        raise HTTPException(status_code=500, detail="FFmpeg audio extraction failed. Ensure FFmpeg is installed.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
