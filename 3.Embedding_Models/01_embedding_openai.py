from dotenv import load_dotenv
load_dotenv()

from langchain_openai import OpenAIEmbeddings

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

query = "I am learning LangChain."

docs = [
    "Free Palestine Free Palestine",
    "All eyes on GAZA"
    "Masjid-Al-Aqsa is Muslims mosque"
]

# Embed a single query
vector = embedding_model.embed_query(query)
print(vector)

embedded_docs = embedding_model.embed_documents(docs)
print(embedded_docs)