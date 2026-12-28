from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI

def get_llm():
    return ChatOpenAI(
        model="gpt-5.4-mini",
        temperature=0.3,
        max_completion_tokens=100
    )

def main():
    print("Ask me anything?")
    prompt = input("You: ")
    llm = get_llm()
    response = llm.invoke(prompt)
    print(response)

if __name__ == '__main__':
    main()

