# main.py

from llm_model import predict

if __name__ == "__main__":
    news = input("ใส่ข่าว: ")

    result = predict(news)

    print("\n🔍 ผลการตรวจ (LLM):")
    print(result)