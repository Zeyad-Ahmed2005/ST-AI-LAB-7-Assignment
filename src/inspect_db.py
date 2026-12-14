import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="db_simple")
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_collection(name="policy", embedding_function=ef) # type: ignore

print("--- Peeking at the Database ---")
data = collection.peek()
for i in range(len(data['ids'])):
    print(f"ID: {data['ids'][i]} | Document: {data['documents'][i]}") # type: ignore
    print(f"Embedding (sample): {data['embeddings'][i][:3]}...")  # type: ignore