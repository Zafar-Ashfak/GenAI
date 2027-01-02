# Load the TinyLlama model locally from Hugging Face using Langchain-Playground's HuggingFacePipeline, wrap it as a chat model with
# ChatHuggingFace, send a prompt to the locally running model using invoke(), and print the generated response.

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

def get_llm():
    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs=dict(
            temperature=0.2,
            max_new_tokens=100
        )
    )

    return ChatHuggingFace(llm=llm)

def main():
    print("Ask me anything?")
    prompt = input("You: ")
    llm = get_llm()
    response = llm.invoke(prompt)
    print(response.content)

if __name__ == '__main__':
    main()