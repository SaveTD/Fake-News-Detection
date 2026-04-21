from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = "my_model"   # ⭐ ใช้ model ที่ train แล้ว

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    pred = torch.argmax(outputs.logits, dim=1).item()
    
    return "ข่าวปลอม" if pred == 1 else "ข่าวจริง"