from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic


def get_llm():
    return ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0.3
    )


def main():
    print("Ask me anything?")
    prompt = input("You: ")
    llm = get_llm()
    response = llm.invoke(prompt)
    print(f"LLM Reply: {response.content}")


if __name__ == '__main__':
    main()
