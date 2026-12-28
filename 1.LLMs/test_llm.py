from dotenv import load_dotenv

load_dotenv()

from langchain_openai import OpenAI

def get_llm():
    return OpenAI(
        model='gpt-3.5-turbo-instruct',
        temperature=0.3
    )

def main():
    print("Ask me anything?")
    prompt = input("You: ")
    llm = get_llm()
    response = llm.invoke(prompt)
    print(f"LLM Reply: {response}")

if __name__ == '__main__':
    main()


