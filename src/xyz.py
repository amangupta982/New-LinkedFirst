import torch
import open_clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32',
    pretrained='openai'
)
model = model.to(device)

tokenizer = open_clip.get_tokenizer('ViT-B-32')

def is_study_related(image_path):
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    study_labels = [
        "a student studying",
        "books and notebooks",
        "online learning",
        "coding on laptop",
        "classroom",
        "exam preparation"
    ]

    non_study_labels = [
        "movie scene",
        "gaming",
        "party",
        "selfie",
        "entertainment show"
    ]

    texts = study_labels + non_study_labels
    text_tokens = tokenizer(texts).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text_tokens)

        similarity = (image_features @ text_features.T).softmax(dim=-1)

    study_score = similarity[0][:len(study_labels)].sum().item()
    non_study_score = similarity[0][len(study_labels):].sum().item()

    return study_score > non_study_score