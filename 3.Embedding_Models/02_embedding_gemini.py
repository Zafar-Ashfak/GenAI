from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embedding_model = GoogleGenerativeAIEmbeddings(
    model="text-embedding-3-small"
)

query = "I am a RAG expert."

docs = [
    "New Delhi is the capital of India.",
    "RCB is the best team of IPL"
    "CSK is a looser team."
]

# Embed a single query
vector = embedding_model.embed_query(query)
print(vector)

embedded_docs = embedding_model.embed_documents(docs)
print(embedded_docs)