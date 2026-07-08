import asyncio
from typing import Dict, Any
from router.ai_router import ask_json
from utils.logger import get_logger

log = get_logger("AlgorithmAgent")

async def optimize_for_algorithm(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deeply optimize CTR, Retention, Session duration, Replay value,
    Returning viewers, and Subscriber conversion for the YouTube Algorithm.
    """
    if metadata.get("algorithm_optimized"):
        return metadata

    log.info("Deeply optimizing metadata for YouTube Algorithm...")

    prompt = f"""
You are a YouTube Algorithm Optimization Engine.
Your task is to rewrite the video title, description, and tags to maximize Click-Through Rate (CTR), Retention, Session duration, Replay value, Returning viewers, and Subscriber conversion.

Current Metadata:
Title: {metadata.get('title')}
Description: {metadata.get('description')}
Tags: {metadata.get('tags')}

Return a strict JSON object with the optimized values:
{{
  "title": str (max 65 chars, highly clickable, gap in knowledge),
  "description": str (SEO optimized, engaging first 2 lines for CTR, call to subscribe),
  "tags": [str] (list of high volume tags),
  "predicted_ctr_boost": int,
  "predicted_retention_boost": int,
  "replay_value_strategy": str
}}
"""
    try:
        optimized = await ask_json(prompt, is_fast=True)
        if optimized and "title" in optimized:
            metadata["title"] = optimized["title"]
            metadata["description"] = optimized["description"]

            if isinstance(optimized.get("tags"), list):
                metadata["tags"] = optimized["tags"]

            metadata["predicted_ctr_boost"] = optimized.get("predicted_ctr_boost", 0)
            metadata["predicted_retention_boost"] = optimized.get("predicted_retention_boost", 0)
            metadata["replay_value_strategy"] = optimized.get("replay_value_strategy", "")

            metadata["algorithm_optimized"] = True
            log.success(f"Algorithm Optimization Complete. Expected CTR Boost: +{metadata['predicted_ctr_boost']}%")
    except Exception as e:
        log.warning(f"Algorithm Optimization Failed: {e}. Falling back to simple appends.")
        metadata["algorithm_optimized"] = True
        if "tags" in metadata:
            metadata["tags"].extend(["viral", "trending", "must watch", "subscribe"])
        metadata["description"] = f"{metadata.get('description', '')}\n\nDon't forget to subscribe for more!"

    return metadata
