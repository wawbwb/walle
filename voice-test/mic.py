import sounddevice as sd
import soundfile as sf
from pydub import AudioSegment
import time
from pathlib import Path

def record_audio(duration=5, fs=48000, device=None):
    """
    Record audio from the specified device (or default if None),
    save as MP3 file in script directory.
    """
    print(f"Recording started (device={device})...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, device=device)
    sd.wait()
    print("Recording finished.")

    wav_filename = Path(__file__).parent / f"record_{int(time.time())}.wav"
    mp3_filename = wav_filename.with_suffix('.mp3')

    # Save WAV file
    sf.write(str(wav_filename), recording, fs)
    print(f"WAV saved to {wav_filename}")

    # Convert to MP3
    audio = AudioSegment.from_wav(str(wav_filename))
    audio.export(str(mp3_filename), format="mp3")
    print(f"MP3 saved to {mp3_filename}")

    # Delete WAV file
    wav_filename.unlink()

if __name__ == "__main__":
    
    duration_sec = 50  
    record_audio(duration=duration_sec, device=2)
