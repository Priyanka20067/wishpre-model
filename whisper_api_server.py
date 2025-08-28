from fastapi import FastAPI, File, UploadFile
from faster_whisper import WhisperModel
from typing import Dict
import io
 
app = FastAPI()
 
# Load the model
model = WhisperModel("tiny", device="cpu")
 
@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)) -> Dict[str, str]:
    try:
        audio_content = await audio.read()
        audio_file_like = io.BytesIO(audio_content)
        segments, _ = model.transcribe(audio_file_like)  
        transcription_text = ""
        for segment in segments:
            transcription_text += segment.text + " "
        transcription_text = transcription_text.strip()
        return {"transcription": transcription_text}
    except Exception as e:
        return {"error": str(e)}
 
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
