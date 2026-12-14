import chromadb  # type: ignore
from chromadb.utils import embedding_functions # type: ignore
import requests
import uuid

# 1. Setup ChromaDB
from pathlib import Path
client = chromadb.PersistentClient(path=str(Path(__file__).resolve().parent.parent / "db_advanced"))

# 2. Use OLLAMA for embeddings
print("Initializing Ollama embedding function...")
ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings"
)
collection = client.get_or_create_collection(name="frankenstein", embedding_function=ef) # type: ignore

# 3. Download the Book
url = "https://www.gutenberg.org/cache/epub/84/pg84.txt"
print(f"Downloading Frankenstein from {url}...")
response = requests.get(url)
text = response.text

# 4. Robust Chunking Function
def chunk_text(text, chunk_size=1000, overlap=100):
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        
        # If we are not at the end of the text, try to find a newline to break on
        if end < text_len:
            # Look for the last newline within the chunk to avoid cutting words
            last_newline = text.rfind('\n', start, end)
            if last_newline != -1:
                end = last_newline + 1  # Include the newline character
        
        chunk = text[start:end].strip()
        if len(chunk) > 50: # Filter out tiny chunks like page numbers
            chunks.append(chunk)
        
        # Move the start pointer forward, minus overlap
        start = end - overlap
        
        # Ensure we always move forward to prevent infinite loops
        if start >= end:
            start = end

    return chunks

# Apply the chunking
print("Chunking text...")
chunks = chunk_text(text, chunk_size=1000, overlap=50)
print(f"Split book into {len(chunks)} chunks.")

# 5. Batch Ingest
batch_size = 50
print(f"Starting ingestion of {len(chunks)} chunks...")

for i in range(0, len(chunks), batch_size):
    batch_docs = chunks[i : i + batch_size]
    batch_ids = [str(uuid.uuid4()) for _ in batch_docs]
    
    collection.add(documents=batch_docs, ids=batch_ids)
    print(f"Ingested batch {i} to {i+len(batch_docs)}")

print("Done! Advanced database saved to 'db_advanced/'.")