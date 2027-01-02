# Import the Groq chat model from Langchain-Playground, load the API key from the .env file, initialize the Groq model with a low
# temperature for focused responses, take a prompt from the user, send it to Groq using Langchain-Playground's invoke() method, and
# print the generated response.

from dotenv import load_dotenv

load_dotenv()
from langchain_groq import ChatGroq

def getllm():
    return ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2)

def main():
    print("Ask me anything?")
    prompt = input("You: ")
    llm = getllm()
    response = llm.invoke(prompt)
    print(response.content[0]["text"])

if __name__ == '__main__':
    main()