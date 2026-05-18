"""
rag/pipeline.py
Pipeline RAG via LlamaIndex + ChromaDB
"""

import os
from pathlib import Path
from typing import Optional

import chromadb
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
CHROMA_DIR = Path(__file__).parent.parent / "data" / "chroma_db"
COLLECTION_NAME = "financial_reports"


def build_rag_pipeline(
    data_dir: Optional[Path] = None,
    chroma_dir: Optional[Path] = None,
    embed_model: str = "nomic-embed-text",
    llm_model: str = "mistral",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    force_rebuild: bool = False,
) -> VectorStoreIndex:
    """
    Construit ou charge le pipeline RAG.

    Stratégie de chunking :
    - chunk_size=512 tokens : assez grand pour capturer un KPI + son contexte
    - chunk_overlap=64 : évite de couper une phrase clé entre deux chunks

    Modèle d'embedding : nomic-embed-text (local via Ollama, 768 dimensions)
    Vector store : ChromaDB (persistant sur disque)
    """
    data_dir = data_dir or DATA_DIR
    chroma_dir = chroma_dir or CHROMA_DIR
    chroma_dir.mkdir(parents=True, exist_ok=True)

    # --- Ollama LLM & Embedding ---
    Settings.llm = Ollama(model=llm_model, request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(
        model_name=embed_model,
        base_url="http://localhost:11434",
    )

    # --- ChromaDB client ---
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))

    # Vérifie si la collection existe déjà
    existing_collections = [c.name for c in chroma_client.list_collections()]
    collection_exists = COLLECTION_NAME in existing_collections

    if collection_exists and not force_rebuild:
        print(f"[RAG] Collection '{COLLECTION_NAME}' trouvée. Chargement...")
        chroma_collection = chroma_client.get_collection(COLLECTION_NAME)
    else:
        if collection_exists:
            chroma_client.delete_collection(COLLECTION_NAME)
            print(f"[RAG] Reconstruction de la collection '{COLLECTION_NAME}'...")
        else:
            print(f"[RAG] Création de la collection '{COLLECTION_NAME}'...")
        chroma_collection = chroma_client.create_collection(COLLECTION_NAME)

    chroma_vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=chroma_vector_store)

    # --- Ingestion si besoin ---
    if not collection_exists or force_rebuild:
        print(f"[RAG] Chargement des documents depuis {data_dir}...")
        documents = SimpleDirectoryReader(str(data_dir)).load_data()
        print(f"[RAG] {len(documents)} documents chargés.")

        # Découpage en chunks
        splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        print("[RAG] Génération des embeddings et indexation...")
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            transformations=[splitter],
            show_progress=True,
        )
        print("[RAG] Indexation terminée.")
    else:
        index = VectorStoreIndex.from_vector_store(
            chroma_vector_store,
            storage_context=storage_context,
        )

    return index


def get_query_engine(index: VectorStoreIndex, similarity_top_k: int = 4):
    """
    Retourne un query engine configuré pour la recherche sémantique.

    similarity_top_k=4 : récupère les 4 passages les plus pertinents.
    Suffit pour couvrir plusieurs trimestres sans surcharger le contexte.
    """
    return index.as_query_engine(
        similarity_top_k=similarity_top_k,
        response_mode="tree_summarize",
    )


def get_retriever(index: VectorStoreIndex, similarity_top_k: int = 6):
    """
    Retourne un retriever brut (pour les agents qui veulent les chunks directs).
    """
    return index.as_retriever(similarity_top_k=similarity_top_k)
