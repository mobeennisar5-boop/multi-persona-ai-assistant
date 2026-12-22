"""
vector_store.py
Phase 2 - FR-2.4, FR-2.5

Handles:
- Embedding text chunks locally with all-MiniLM-L6-v2 (no API call)
- Storing chunks in a ChromaDB PersistentClient collection (on disk)
- Retrieving the top 4 most relevant chunks for a question
- Deciding if retrieved chunks are "relevant enough" (similarity threshold)
"""

import hashlib

import chromadb
from sentence_transformers import SentenceTransformer

DB_FOLDER = "chroma_db"          # ChromaDB will create/use this folder on disk
COLLECTION_NAME = "documents"
TOP_K = 4                        # FR-2.5: retrieve top 4 chunks

# Similarity threshold: ChromaDB returns "distance" (lower = more similar)
# when using default cosine-like distance. If the closest chunk's distance
# is above this number, we treat it as "not relevant enough".
# This value is a reasonable starting point, not a proven scientific constant -
# we may need to tune it after testing with your real documents.
DISTANCE_THRESHOLD = 1.0

_embedding_model = None
_chroma_client = None
_collection = None


def get_embedding_model():
    """Load the local embedding model once, reuse it after that (it's slow to load)."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def get_collection():
    """
    Connect to the local persistent ChromaDB collection.
    Recreates an empty collection if it's missing/corrupted (Section 8).
    """
    global _chroma_client, _collection

    if _collection is not None:
        return _collection

    try:
        _chroma_client = chromadb.PersistentClient(path=DB_FOLDER)
        _collection = _chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    except Exception:
        # Section 8: ChromaDB collection missing or corrupted on startup
        # -> recreate an empty collection, notify caller (handled in app.py)
        _chroma_client = chromadb.PersistentClient(path=DB_FOLDER)
        _collection = _chroma_client.create_collection(name=COLLECTION_NAME)

    return _collection


def add_chunks(chunks):
    """
    Embed and store a list of chunks.
    chunks: list of dicts like {"text": ..., "source": filename}

    New files are added next to the old ones (FR-2.1). The same file uploaded
    again replaces its own chunks.
    """
    if not chunks:
        return

    collection = get_collection()
    model = get_embedding_model()

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts).tolist()

    # The ID comes from the file name and the chunk's position. Uploading the same
    # file again replaces its chunks instead of storing them twice.
    ids = [
        f"{hashlib.sha1(c['source'].encode('utf-8')).hexdigest()[:12]}_{i}"
        for i, c in enumerate(chunks)
    ]

    metadatas = [{"source": c["source"]} for c in chunks]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas
    )


def query_chunks(question):
    """
    Retrieve the top TOP_K most relevant chunks for a question (FR-2.5).

    Returns a dict:
        {
            "found": True/False,
            "chunks": [ {"text": ..., "source": ...}, ... ]
        }

    "found" is False if there are no documents yet, or if the best match
    is not close enough (below our similarity threshold) - in that case
    the caller (app.py) must tell the user it could not find an answer
    in the documents, not fall back to guessing.
    """
    collection = get_collection()

    if collection.count() == 0:
        return {"found": False, "chunks": []}

    model = get_embedding_model()
    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(TOP_K, collection.count())
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not documents:
        return {"found": False, "chunks": []}

    # FR-2.5: if the closest chunk is not relevant enough, report "not found"
    best_distance = min(distances) if distances else None
    if best_distance is None or best_distance > DISTANCE_THRESHOLD:
        return {"found": False, "chunks": []}

    chunks = [
        {"text": documents[i], "source": metadatas[i].get("source", "unknown")}
        for i in range(len(documents))
    ]

    return {"found": True, "chunks": chunks}


def get_document_count():
    """Return how many chunks are currently stored (useful for the sidebar UI)."""
    collection = get_collection()
    return collection.count()
