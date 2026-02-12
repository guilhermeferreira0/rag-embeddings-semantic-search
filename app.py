import os
import docx

from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# =========================
# CONFIG
# =========================
DOCS_PATH = f"{Path.cwd()}/docs"
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not DOCS_PATH:
    raise ValueError("DOCS_PATH not defined")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not defined")

INDEX_NAME = "livro-python"
NAMESPACE = "ns1"

# MiniLM dimensão
DIMENSION = 384

# =========================
# EMBEDDING MODEL
# =========================
model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# LOAD DOCX FILES
# =========================
text_chunks = []

for f_name in os.listdir(DOCS_PATH):
    if not f_name.endswith(".docx"):
        continue  # só DOCX

    doc_path = os.path.join(DOCS_PATH, f_name)
    doc = docx.Document(doc_path)

    for p in doc.paragraphs:
        txt = p.text.strip()
        if len(txt.split()) >= 10:
            text_chunks.append(txt)

print("Chunks carregados:", len(text_chunks))

# =========================
# CREATE EMBEDDINGS
# =========================
chunks_with_embeddings = []

for chunk in text_chunks:
    emb = model.encode(chunk).tolist()
    chunks_with_embeddings.append(
        {"text": chunk, "embedding": emb}
    )

# =========================
# PINECONE INIT
# =========================
pc = Pinecone(api_key=PINECONE_API_KEY)
pc.delete_index(INDEX_NAME)

# =========================
# CREATE INDEX (IF NEEDED)
# =========================
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

# connect
index = pc.Index(INDEX_NAME)

# =========================
# UPSERT VECTORS
# =========================
batch_size = 64

for i in range(0, len(chunks_with_embeddings), batch_size):
    batch = chunks_with_embeddings[i:i + batch_size]

    vectors = []
    for j, item in enumerate(batch):
        vectors.append({
            "id": f"chunk-{i+j}",
            "values": item["embedding"],
            "metadata": {"text": item["text"]}
        })

    index.upsert(vectors=vectors, namespace=NAMESPACE)

print("Upsert finalizado.")

# =========================
# SEARCH FUNCTION
# =========================
def search_docs(query, top_k=5):
    query_vec = model.encode(query).tolist()

    res = index.query(
        vector=query_vec,
        top_k=top_k,
        namespace=NAMESPACE,
        include_metadata=True
    )

    results = []
    for match in res["matches"]:
        results.append({
            "score": match["score"],
            "text": match["metadata"]["text"]
        })

    return results


# =========================
# TEST SEARCH
# =========================
prompt = "Como funciona o uso da tecnologia na sala de aula?"
print(f"prompt: {prompt}")
matches = search_docs(prompt)

for m in matches:
    print(f"{m['score']:.3f} -> {m['text']}")
