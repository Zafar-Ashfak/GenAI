from langchain_ollama import ChatOllama

def get_llm():
    return ChatOllama(
        model="qwen3:4b",
        temperature=0.2
    )

def main():
    print("Ask me anything?")
    prompt = input("You: ")
    llm = get_llm()
    response = llm.invoke(prompt)
    print(response.content)

if __name__ == '__main__':
    main()


