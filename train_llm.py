# train_llm.py

import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from transformers.utils import logging

# 🔥 ปิด log รก ๆ
logging.set_verbosity_error()

# โหลด data
df = pd.read_csv("data.csv")

# แปลงเป็น Dataset
dataset = Dataset.from_pandas(df)

# โหลด tokenizer + model
model_name = "airesearch/wangchanberta-base-att-spm-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 🔥 แก้ตรงนี้สำคัญสุด (fix length)
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128   # ⭐ FIX ERROR หลัก
    )

dataset = dataset.map(tokenize, batched=True)

# เปลี่ยนชื่อ column
dataset = dataset.rename_column("label", "labels")

# เอา column ที่ไม่ใช้ทิ้ง (กัน error แฝง)
dataset = dataset.remove_columns(["text"])

# format ให้ pytorch
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# โหลด model
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    ignore_mismatched_sizes=True
)

# ตั้งค่า train
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    num_train_epochs=3,
    logging_steps=10,
    save_steps=10,
    save_total_limit=1,     # 🔥 ไม่ให้ save เยอะ
    logging_dir="./logs"
)

# train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

trainer.train()

# save model
trainer.save_model("my_model")
tokenizer.save_pretrained("my_model")