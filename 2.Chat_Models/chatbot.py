from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

llm = ChatOllama(
    model="qwen3:4b",
    temperature=0.2
)


def main():
    mode = input(
        "Enter mode of AI: \n"
        "Type a for Angry, f for Funny, or s for Sad: "
    )

    if mode == "a":
        ai_mode = "You are an angry AI assistant. Give aggressive responses."
    elif mode == "f":
        ai_mode = "You are a funny AI assistant. Give funny responses."
    elif mode == "s":
        ai_mode = "You are a sad AI assistant. Give sad responses."
    else:
        ai_mode = "You are a helpful AI assistant. Give normal responses."
    messages = [
        SystemMessage(content=ai_mode)
    ]
    print("-----------------Welcome -----------------  ")
    print("\n\nType exit or quit to close the chat!")

    print("What's in your mind")

    while True:
        prompt = input("You: ")
        messages.append(HumanMessage(content=prompt))
        if prompt == "exit" or prompt == "quit":
            break

        response = llm.invoke(messages)
        messages.append(AIMessage(content=response.content))
        print(f"Bot: {response.content}")

    print(f"__________________________________"
          f"\n\n\n{messages}")


main()
