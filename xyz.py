import os
import shutil
import torch
import open_clip
from PIL import Image

from nsfw_check import is_vulgar
from video_utils import extract_frames
from audio_utils import audio_is_clean


# ======================================================
# CONFIG
# ======================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Change this to test different files
FILE_PATH = os.path.join(BASE_DIR, "test.mp4")   # test.jpg OR test.mp4

FRAME_DIR = os.path.join(BASE_DIR, "frames")
VIDEO_STUDY_THRESHOLD = 0.6   # 60% frames must be study-related


# ======================================================
# LOAD CLIP MODEL (ONCE)
# ======================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="openai"
)
model = model.to(device)
model.eval()

tokenizer = open_clip.get_tokenizer("ViT-B-32")


# ======================================================
# LABELS
# ======================================================

study_labels = [
    "a student studying",
    "books and notebooks",
    "coding on laptop",
    "online class",
    "exam preparation",
    "teacher explaining"
]

non_study_labels = [
    "selfie",
    "party",
    "movie scene",
    "gaming",
    "entertainment",
    "dance reel"
]

labels = study_labels + non_study_labels


# ======================================================
# IMAGE ANALYSIS FUNCTION
# ======================================================

def analyze_image(image_path):
    """
    Analyze a single image:
    - NSFW check
    - Study relevance (CLIP)

    Returns:
        allowed (bool), reason (str)
    """

    # -------- NSFW CHECK --------
    vulgar, nsfw_scores = is_vulgar(image_path)
    print(f"🔞 NSFW scores ({os.path.basename(image_path)}):", nsfw_scores)

    if vulgar:
        return False, "NSFW content detected"

    # -------- CLIP CHECK --------
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    text_tokens = tokenizer(labels).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text_tokens)
        similarity = (image_features @ text_features.T).softmax(dim=-1)

    study_score = similarity[0][:len(study_labels)].sum().item()
    non_study_score = similarity[0][len(study_labels):].sum().item()

    print(
        f"📊 {os.path.basename(image_path)} | "
        f"Study={study_score:.3f}, NonStudy={non_study_score:.3f}"
    )

    if study_score > non_study_score:
        return True, "Study related"
    else:
        return False, "Not study related"


# ======================================================
# MAIN LOGIC
# ======================================================

if not os.path.exists(FILE_PATH):
    print("❌ File not found:", FILE_PATH)
    exit()


# ---------------- IMAGE ----------------
if FILE_PATH.lower().endswith((".jpg", ".jpeg", ".png")):
    print("🖼️ Image detected")

    allowed, reason = analyze_image(FILE_PATH)

    if allowed:
        print("✅ Image upload ALLOWED (study related)")
    else:
        print(f"❌ Image upload BLOCKED ({reason})")


# ---------------- VIDEO / REEL ----------------
elif FILE_PATH.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
    print("🎬 Video detected (reel)")

    # -------- AUDIO CHECK --------
    print("🔊 Checking audio content...")
    audio_ok, audio_info = audio_is_clean(FILE_PATH)
    print("🗣️ Audio analysis:", audio_info)

    if not audio_ok:
        print("❌ Video upload BLOCKED (vulgar / toxic audio detected)")
        exit()

    # -------- FRAME EXTRACTION --------
    print("⏳ Extracting frames...")
    frame_count = extract_frames(FILE_PATH, FRAME_DIR, fps=1)

    if frame_count == 0:
        print("❌ No frames extracted")
        exit()

    study_frames = 0
    total_frames = 0

    for frame_file in os.listdir(FRAME_DIR):
        frame_path = os.path.join(FRAME_DIR, frame_file)

        allowed, reason = analyze_image(frame_path)
        total_frames += 1

        # Hard block if ANY NSFW frame
        if not allowed and reason == "NSFW content detected":
            print("❌ NSFW frame detected → VIDEO BLOCKED")
            shutil.rmtree(FRAME_DIR)
            exit()

        if allowed:
            study_frames += 1

    shutil.rmtree(FRAME_DIR)

    ratio = study_frames / total_frames
    print(f"📈 Study frame ratio: {ratio:.2f}")

    if ratio >= VIDEO_STUDY_THRESHOLD:
        print("✅ Video upload ALLOWED (study related)")
    else:
        print("❌ Video upload BLOCKED (not study related)")


# ---------------- UNSUPPORTED ----------------
else:
    print("❌ Unsupported file type")