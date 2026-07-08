import io
from pydub import AudioSegment

def normalize_to_wav(file_bytes):
    """
    Takes raw audio bytes of any format (webm, mp3, ogg, etc.)
    and returns standardized WAV bytes.
    """
    try:
        # Load audio from bytes (pydub automatically detects the format)
        audio = AudioSegment.from_file(io.BytesIO(file_bytes))
        
        # Ensure it is mono (1 channel) so librosa doesn't throw the 2D array error
        audio = audio.set_channels(1)
        
        # Export as standard WAV back into memory
        wav_io = io.BytesIO()
        audio.export(wav_io, format="wav")
        
        return wav_io.getvalue()
    except Exception as e:
        raise ValueError(f"Could not convert audio: {str(e)}")