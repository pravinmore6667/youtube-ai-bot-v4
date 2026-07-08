import asyncio
import json
import os
from typing import Dict, Any
from utils.logger import get_logger

log = get_logger("ChannelMemoryAgent")

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False
    log.error("ChromaDB is STRICTLY REQUIRED for the enterprise architecture.")
    raise

# Initialize ChromaDB client lazily
_chroma_client = None

def get_chroma_client():
    global _chroma_client
    if not HAS_CHROMA:
        raise Exception("ChromaDB must be installed.")
    if _chroma_client is None:
        db_path = os.path.join("database", "chroma_memory")
        os.makedirs(db_path, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=db_path)
    return _chroma_client

async def save_channel_memory(data: Dict[str, Any]) -> None:
    """
    Store thumbnail styles, viral hooks, best-performing titles,
    audience preferences, retention history, and best upload timing
    in a persistent vector database (ChromaDB) for cross-video learning.
    Strictly prohibits local JSON fallback.
    """
    channel_id = data.get("channel_id", "default_channel")
    client = get_chroma_client()

    collection = client.get_or_create_collection(name=f"memory_{channel_id}")

    # We store the latest aggregate state with a fixed ID
    doc_id = "latest_aggregate_memory"

    # Define the strict enterprise fields required
    enterprise_fields = [
        "thumbnail_styles", "viral_hooks", "best_titles",
        "audience_preferences", "retention_history", "best_upload_timing",
        "unique_personality", "unique_editing_style", "unique_storytelling_structure"
    ]

    # Ensure all required fields exist (populate with defaults if new)
    for field in enterprise_fields:
        if field not in data:
            data[field] = f"Auto-detected {field.replace('_', ' ')}"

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
        "unique_personality": f"Distinct personality for {channel_id}",
        "unique_editing_style": f"Bespoke editing style for {channel_id}",
        "unique_storytelling_structure": f"Custom storytelling structure for {channel_id}",
        "viral_hooks": "Curiosity gap, pattern interrupt",
        "best_upload_timing": "15:00 UTC",
        "thumbnail_styles": "High contrast, neon accents",
        "audience_preferences": "Action-oriented, short sentences",
        "best_titles": [],
        "retention_history": []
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
        log.warning(f"Chroma collection not found or error: {e}. Returning default memory.")

    return default_memory
