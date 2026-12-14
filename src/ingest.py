"""Build the Simple RAG ChromaDB collection from the company policy file.

This script can be launched from any working directory:
    python src/ingest.py
or:
    python ingest.py   # when the current directory is src/
"""

from pathlib import Path

import chromadb  # type: ignore
from chromadb.utils import embedding_functions  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "db_simple"
POLICY_PATH = ROOT / "docs" / "company_policy.txt"


def main() -> None:
    print(f"Reading policy file: {POLICY_PATH}")
    if not POLICY_PATH.is_file():
        raise FileNotFoundError(f"Company policy file not found: {POLICY_PATH}")

    with POLICY_PATH.open("r", encoding="utf-8") as file:
        documents = [line.strip() for line in file if line.strip()]

    if not documents:
        raise ValueError(f"No policy facts found in {POLICY_PATH}")

    print(f"Found {len(documents)} policy facts.")
    print("Initializing Sentence Transformers embedding function...")
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    print(f"Opening ChromaDB at: {DB_PATH}")
    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_or_create_collection(
        name="policy", embedding_function=embedding_function
    )

    ids = [f"policy_{index}" for index in range(len(documents))]
    # Upsert keeps repeated runs safe and avoids duplicate-ID errors.
    collection.upsert(documents=documents, ids=ids)

    print(f"Simple ingestion complete: {collection.count()} records in '{DB_PATH}'.")


if __name__ == "__main__":
    main()
