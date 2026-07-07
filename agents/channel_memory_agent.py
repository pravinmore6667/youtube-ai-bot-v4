import asyncio
import json
import os
from typing import Dict, Any
from utils.logger import get_logger
import chromadb
from chromadb.config import Settings

log = get_logger("ChannelMemoryAgent")

# Initialize ChromaDB client lazily
_chroma_client = None

def get_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        db_path = os.path.join("database", "chroma_memory")
        os.makedirs(db_path, exist_ok=True)
        try:
            _chroma_client = chromadb.PersistentClient(path=db_path)
            log.info("Initialized ChromaDB client successfully.")
        except Exception as e:
            log.error(f"Failed to initialize ChromaDB. It is required for Enterprise mode: {e}")
            raise e
    return _chroma_client

async def save_channel_memory(data: Dict[str, Any]) -> None:
    """
    Store thumbnail styles, viral hooks, best-performing titles,
    audience preferences, retention history, and best upload timing
    in a persistent vector database (ChromaDB) for cross-video learning.
    """
    channel_id = data.get("channel_id", "default_channel")
    client = get_chroma_client()

    collection = client.get_or_create_collection(name=f"memory_{channel_id}")

    # We store the latest aggregate state with a fixed ID
    doc_id = "latest_aggregate_memory"

    # Serialize metadata properly
    metadata = {}
    for k, v in data.items():
        if isinstance(v, (str, int, float, bool)):
            metadata[k] = v
        else:
            metadata[k] = json.dumps(v)

    document = json.dumps(data)

    # Add or update
    collection.upsert(
        documents=[document],
        metadatas=[metadata],
        ids=[doc_id]
    )
    log.info(f"Saved real vector memory for channel: {channel_id}")


async def get_channel_memory(channel_id: str) -> Dict[str, Any]:
    """
    Retrieve stored channel memory to maintain unique personality,
    editing style, and storytelling structure using ChromaDB.
    """
    client = get_chroma_client()
    default_memory = {
        "preferred_hook_style": "Curiosity gap",
        "best_upload_timing": "15:00 UTC",
        "editing_style": "Fast-paced, high energy",
        "thumbnail_style": "High contrast, neon accents",
        "audience_preferences": "Action-oriented, short sentences"
    }

    try:
        collection = client.get_collection(name=f"memory_{channel_id}")
        result = collection.get(ids=["latest_aggregate_memory"])
        if result and result.get("documents") and len(result["documents"]) > 0:
            doc = result["documents"][0]
            memory = json.loads(doc)
            log.info(f"Retrieved real vector memory for channel: {channel_id}")
            return {**default_memory, **memory}
    except Exception as e:
        log.warning(f"Chroma collection not found or empty for channel {channel_id}: {e}. Returning default memory.")

    return default_memory
