"""Simple and advanced RAG in one Gradio app (one tab each).

Place this file in app/ and run it from the project root:
    python app/main.py
Build the databases first with the scripts in src/.
"""

from pathlib import Path

import chromadb  # type: ignore
import gradio as gr  # type: ignore
import requests
from chromadb.utils import embedding_functions  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen3.5:4b"


def load_collection(db_folder, name, embedding_function):
    """Open an existing Chroma collection created by an ingestion script."""
    client = chromadb.PersistentClient(path=str(ROOT / db_folder))
    return client.get_collection(name=name, embedding_function=embedding_function)


def generate(prompt):
    """Send a prompt to the local Ollama model and return its answer."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": LLM_MODEL, "prompt": prompt, "stream": False},
            timeout=600,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise gr.Error(f"Ollama request failed: {error}")
    return response.json().get("response", "Error")


def query_simple(question):
    """Company policy: retrieve the single closest line."""
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = load_collection("db_simple", "policy", ef)

    results = collection.query(query_texts=[question], n_results=1)
    context = results["documents"][0][0]
    prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
    return generate(prompt), context


def query_advanced(question):
    """Frankenstein: retrieve the top 3 chunks."""
    ef = embedding_functions.OllamaEmbeddingFunction(
        model_name="nomic-embed-text", url=f"{OLLAMA_URL}/api/embeddings"
    )
    collection = load_collection("db_advanced", "frankenstein", ef)

    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])
    prompt = f"Using ONLY this context:\n{context}\n\nAnswer: {question}"
    return generate(prompt), context


simple_ui = gr.Interface(
    fn=query_simple,
    inputs=gr.Textbox(label="Question"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used")],
    title="Simple RAG",
    description="Ask about the company policy.",
    examples=[["What is the coffee machine code?"]],
    cache_examples=False,
)

advanced_ui = gr.Interface(
    fn=query_advanced,
    inputs=gr.Textbox(label="Question"),
    outputs=[
        gr.Textbox(label="Answer"),
        gr.Textbox(label="Context Used", lines=25),
    ],
    title="Frankenstein RAG",
    description="Ask a question about the novel.",
    examples=[["Who created the monster?"]],
    cache_examples=False,
)

gui = gr.TabbedInterface(
    [simple_ui, advanced_ui], ["Simple RAG", "Advanced RAG"]
)

if __name__ == "__main__":
    gui.launch(server_port=8000)
