from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI

def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen"
    )

def main():
    print("Ask me anything?")
    prompt = input("You: ")
    llm = get_llm()
    response = llm.invoke(prompt)
    print(f"LLM Reply: {response.content}")

if __name__ == '__main__':
    main()