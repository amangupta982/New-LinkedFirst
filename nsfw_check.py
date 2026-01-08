from transformers import pipeline
from PIL import Image

nsfw_classifier = pipeline(
    "image-classification",
    model="Falconsai/nsfw_image_detection",
    framework="pt"   # 👈 THIS LINE FIXES EVERYTHING
)

def is_vulgar(image_path, threshold=0.6):
    image = Image.open(image_path).convert("RGB")
    results = nsfw_classifier(image)

    scores = {item["label"]: item["score"] for item in results}
    nsfw_score = scores.get("nsfw", 0.0)

    return nsfw_score > threshold, scores