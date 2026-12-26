"""Retrieve local response notes and request an explanation from Gemini."""

import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from google import genai


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def build_knowledge_index(knowledge_dir: Path, persist_dir: Path) -> Any:
    note_paths = sorted(
        path
        for path in knowledge_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}
    )
    notes = [
        (path, path.read_text(encoding="utf-8").strip())
        for path in note_paths
    ]
    notes = [(path, text) for path, text in notes if text]
    if not notes:
        raise FileNotFoundError(
            f"No non-empty Markdown or text notes found in {knowledge_dir}."
        )

    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(
        name="sentinelai-knowledge",
        embedding_function=DefaultEmbeddingFunction(),
    )
    collection.upsert(
        ids=[path.relative_to(knowledge_dir).as_posix() for path, _ in notes],
        documents=[text for _, text in notes],
        metadatas=[{"source": path.name} for path, _ in notes],
    )
    return collection


def retrieve_notes(collection: Any, attack_class: str, limit: int = 3) -> list[str]:
    count = collection.count()
    if count == 0:
        raise ValueError("The local knowledge index contains no notes.")
    results = collection.query(
        query_texts=[f"{attack_class} network intrusion explanation and response"],
        n_results=min(limit, count),
    )
    return results["documents"][0]


def explain_attack(attack_class: str, notes: list[str]) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add your key to the local .env file."
        )
    if not notes:
        raise ValueError("No retrieved knowledge notes are available for this class.")

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are explaining an intrusion-detection alert to a network defender. "
        "The model predicts only a broad traffic class, not a confirmed incident. "
        "Explain what this class can indicate, list practical defensive checks and "
        "mitigations, and state that the alert must be verified against local context. "
        "Do not claim certainty or recommend offensive actions.\n\n"
        f"Predicted class: {attack_class}\n\n"
        "Retrieved local response notes:\n"
        + "\n\n".join(notes)
    )
    response = client.models.generate_content(
        model=DEFAULT_GEMINI_MODEL,
        contents=prompt,
    )
    explanation = response.text
    if not explanation:
        raise RuntimeError("Gemini returned an empty explanation.")
    return explanation
