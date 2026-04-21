import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# โหลด dataset
data = pd.read_csv("data.csv")

texts = data["text"]
labels = data["label"]

# แปลงข้อความเป็นตัวเลข
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# train model
model = LogisticRegression()
model.fit(X, labels)

def predict(text):
    X_input = vectorizer.transform([text])
    pred = model.predict(X_input)[0]
    return "ข่าวปลอม" if pred == 1 else "ข่าวจริง"