# Import Hugging Face's endpoint and chat model classes through Langchain-Playground, load the Hugging Face API credentials from the .env
# file, configure the GPT-OSS-20B model using HuggingFaceEndpoint, wrap it with ChatHuggingFace to use it as a chat model.

from dotenv import load_dotenv

load_dotenv()
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

def get_llm():
    llm = HuggingFaceEndpoint(
        repo_id="openai/gpt-oss-20b",
        task='text-generation',
        temperature=0.2
    )

    return ChatHuggingFace(llm=llm)

def main():
    print("Ask me anything?")

    prompt = input("You: ")
    llm = get_llm()
    response = llm.invoke(prompt)
    print(response.content[0]["text"])

if __name__ == '__main__':
    main()


