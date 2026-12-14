import chromadb # type: ignore
from chromadb.utils import embedding_functions # type: ignore

# 1. Setup ChromaDB (Persistent saves to disk)
client = chromadb.PersistentClient(path="../db_simple")

# 2. Default Embedding Function (Sentence Transformers)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# 3. Create Collection (The "Table")
collection = client.get_or_create_collection(name="policy", embedding_function=ef) # type: ignore

# 4. Read and Chunk Data
with open("../docs/company_policy.txt", "r") as f:
    # Split by lines to create separate facts
    documents = [
        line for line in f.read().split('\n') 
        if line.strip()]

ids = [f"id_{i}" for i in range(len(documents))]

# 5. Add to DB (Vectors are created automatically here!)
collection.add(documents=documents, ids=ids)
print("Simple ingestion complete!")