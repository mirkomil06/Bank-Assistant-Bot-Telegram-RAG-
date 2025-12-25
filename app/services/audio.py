from pathlib import Path
from pydub import AudioSegment
import uuid

TMP_DIR = Path(__file__).resolve().parents[2] / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

def ogg_to_wav(ogg_path: Path) -> Path:
    wav_path = TMP_DIR / f"{uuid.uuid4().hex}.wav"
    # Requires ffmpeg/avlib for ogg decoding via pydub.
    audio = AudioSegment.from_file(ogg_path, format="ogg")
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(wav_path, format="wav")
    return wav_path
