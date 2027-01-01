from langchain_ollama import OllamaEmbeddings

embedding_model = OllamaEmbeddings(
    model="qwen3-embedding:4b"
)

query = "RAG lets AI pull fresh facts from external sources before writing accurate answers without retraining."

docs = [
    "LangChain is a framework for developing LLM applications.",
    "RAG combines information retrieval with language generation.",
    "Embeddings convert text into numerical vectors.",
    "Vector databases store and retrieve embedding vectors.",
    "LangGraph helps build stateful agentic AI workflows."
]

# Embed a single query
embedded_vector = embedding_model.embed_query(query)
print(f"========== Single Query Embedding ==========  \n{embedded_vector}")

print("\n\n\n\n")

# Embed multiple document
embedded_docs = embedding_model.embed_documents(docs)
print(f"========== Multiple Document Embeddings ========== \n {embedded_docs}")