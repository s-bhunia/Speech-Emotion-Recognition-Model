from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pickle
import io
import librosa
import soundfile
import numpy as np


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

with open("../emotion_model.pkl", "rb") as f:
    model = pickle.load(f)

def extract_feature_from_bytes(file_bytes, mfcc=True, chroma=True, mel=True):
    with soundfile.SoundFile(io.BytesIO(file_bytes)) as sound_file:
        X = sound_file.read(dtype="float32")
        sample_rate = sound_file.samplerate
        
        # Audio is guaranteed mono now, but keeping this as a failsafe
        if X.ndim > 1:
            X = np.mean(X, axis=1)
            
        if chroma:
            stft = np.abs(librosa.stft(X))
            
        result = np.array([])
        
        if mfcc:
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            result = np.hstack((result, mfccs))
            
        if chroma:
            chroma_feature = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
            result = np.hstack((result, chroma_feature))
            
        if mel:
            mel_feature = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
            result = np.hstack((result, mel_feature))
            
    return result

@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)):
    try:
        # File is already a clean WAV straight from the frontend
        wav_bytes = await file.read()
        
        features = extract_feature_from_bytes(wav_bytes, mfcc=True, chroma=True, mel=True)
        features = features.reshape(1, -1)
        
        prediction = model.predict(features)[0]
        
        return {"status": "success", "emotion": prediction}
    
    except Exception as e:
        return {"status": "error", "message": str(e)}