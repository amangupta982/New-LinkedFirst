import os
import whisper
from moviepy.editor import VideoFileClip
from transformers import pipeline


# Load models once
whisper_model = whisper.load_model("base")

toxic_classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert",
    top_k=None
)


def extract_audio(video_path, audio_path="audio.wav"):
    clip = VideoFileClip(video_path)

    # ✅ FIX: handle videos with NO audio
    if clip.audio is None:
        clip.close()
        return None

    clip.audio.write_audiofile(audio_path, logger=None)
    clip.close()
    return audio_path


def audio_is_clean(video_path, threshold=0.6):
    audio_path = extract_audio(video_path)

    # ✅ FIX: no audio → safe
    if audio_path is None:
        return True, "No audio track detected"

    # Speech → Text
    result = whisper_model.transcribe(audio_path)
    text = result["text"].strip()

    # Remove temp audio
    os.remove(audio_path)

    # No speech detected
    if len(text) == 0:
        return True, "No speech detected"

    # Toxicity detection
    predictions = toxic_classifier(text)
    scores = {item["label"]: item["score"] for item in predictions[0]}

    toxic_score = max(scores.values())

    if toxic_score > threshold:
        return False, scores

    return True, scores