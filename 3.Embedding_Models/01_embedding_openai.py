from dotenv import load_dotenv
load_dotenv()

from langchain_openai import OpenAIEmbeddings

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

query = "I am learning LangChain."

vector = embedding_model.embed_query(query)

print(vector)