"""Simple RAG and multi-novel RAG in one Gradio app.

Place this file in app/ and run it from the project root:
    python app/main.py
Build the databases first with the scripts in src/.
"""

import hashlib
import re
from pathlib import Path

import chromadb  # type: ignore
import gradio as gr  # type: ignore
import requests
from chromadb.utils import embedding_functions  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen3.5:4b"
CHUNK_SIZE = 1000
OVERLAP = 50
BATCH_SIZE = 50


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


def ollama_embeddings():
    return embedding_functions.OllamaEmbeddingFunction(
        model_name="nomic-embed-text", url=f"{OLLAMA_URL}/api/embeddings"
    )


def novel_client():
    return chromadb.PersistentClient(path=str(ROOT / "db_advanced"))


def list_novels():
    """Return (title, collection name) pairs for every stored novel."""
    return sorted(
        ((c.metadata or {}).get("title", c.name.title()), c.name)
        for c in novel_client().list_collections()
    )


def collection_name(title):
    """Turn a title into a valid, stable Chroma collection name."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60].strip("-")
    if len(slug) >= 3 and title.isascii():
        return slug
    return "novel-" + hashlib.sha1(title.lower().encode()).hexdigest()[:12]


def chunk_text(text):
    """Split into overlapping chunks, breaking at a newline or space."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        if end < len(text):
            # Only break in the second half, so each step always moves forward.
            middle = start + CHUNK_SIZE // 2
            cut = text.rfind("\n", middle, end)
            if cut == -1:
                cut = text.rfind(" ", middle, end)
            if cut != -1:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - OVERLAP
    return chunks


def add_novel(file_path, title, progress=gr.Progress()):
    """Chunk, embed and store an uploaded .txt novel."""
    if not file_path:
        raise gr.Error("Upload a .txt file first.")
    title = (title or "").strip() or Path(file_path).stem
    try:
        text = Path(file_path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise gr.Error("Save the file with UTF-8 encoding and try again.")
    chunks = chunk_text(text.replace("\r\n", "\n"))
    if not chunks:
        raise gr.Error("The file is empty.")

    client = novel_client()
    name = collection_name(title)
    # Adding the same title again replaces it instead of duplicating it.
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(
        name=name,
        embedding_function=ollama_embeddings(),
        metadata={"title": title},
    )
    try:
        for i in progress.tqdm(range(0, len(chunks), BATCH_SIZE), desc="Embedding"):
            batch = chunks[i : i + BATCH_SIZE]
            collection.add(
                documents=batch, ids=[f"chunk-{i + j}" for j in range(len(batch))]
            )
    except Exception as error:
        client.delete_collection(name)  # do not keep a half-loaded book
        raise gr.Error(f"Could not add the novel: {error}")

    return (
        f"Added '{title}' ({len(chunks)} chunks).",
        gr.Dropdown(choices=list_novels(), value=name),
    )


def query_novel(novel, question):
    """Retrieve the top 3 chunks from the chosen novel."""
    if not novel:
        raise gr.Error("Add or choose a novel first.")
    collection = load_collection("db_advanced", novel, ollama_embeddings())

    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])
    prompt = f"Using ONLY this context:\n{context}\n\nAnswer: {question}"
    return generate(prompt), context


def refresh_novels():
    novels = list_novels()
    return gr.Dropdown(choices=novels, value=novels[0][1] if novels else None)


simple_ui = gr.Interface(
    fn=query_simple,
    inputs=gr.Textbox(label="Question"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used")],
    title="Simple RAG",
    description="Ask about the company policy.",
    examples=[["What is the coffee machine code?"]],
    cache_examples=False,
)

with gr.Blocks() as novel_ui:
    gr.Markdown("## Novel RAG\nAdd a book, choose it, then ask about it.")
    with gr.Accordion("Add a novel", open=False):
        upload = gr.File(label="Novel (.txt)", file_types=[".txt"], type="filepath")
        title_box = gr.Textbox(label="Title (optional)")
        add_button = gr.Button("Add novel")
        status = gr.Textbox(label="Status")
    novel_list = gr.Dropdown(label="Novel", choices=[])
    question_box = gr.Textbox(label="Question")
    ask_button = gr.Button("Ask", variant="primary")
    answer_box = gr.Textbox(label="Answer")
    context_box = gr.Textbox(label="Context Used", lines=25)

    add_button.click(add_novel, [upload, title_box], [status, novel_list])
    ask_button.click(query_novel, [novel_list, question_box], [answer_box, context_box])
    question_box.submit(query_novel, [novel_list, question_box], [answer_box, context_box])

with gr.Blocks() as gui:
    with gr.Tab("Simple RAG"):
        simple_ui.render()
    with gr.Tab("Novel RAG"):
        novel_ui.render()
    gui.load(refresh_novels, outputs=novel_list)

if __name__ == "__main__":
    gui.launch(server_port=8000)
