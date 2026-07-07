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

    prompt = f"""
You are an Enterprise YouTube Algorithm Optimization Engine.
Your task is to rewrite the video title, description, and tags to maximize Click-Through Rate (CTR), Retention, Session duration, Replay value, Returning viewers, and Subscriber conversion.

Current Metadata:
Title: {metadata.get('title')}
Description: {metadata.get('description')}
Tags: {metadata.get('tags')}

Please apply advanced algorithm principles:
1. Title must create a strong curiosity gap (max 65 chars).
2. Description must hook the viewer in the first 2 lines, incorporate secondary keywords, and include a strong call-to-action for subscriber conversion.
3. Tags must combine broad niche keywords with highly specific long-tail keywords.

Return a strict JSON object with the optimized values:
{{
  "title": str (optimized for CTR and returning viewers),
  "description": str (SEO optimized, engaging, strong CTA),
  "tags": [str] (list of 15-20 high volume and long-tail tags)
}}
"""
    log.info("Optimizing metadata for YouTube algorithm...")
    try:
        optimized = await ask_json(prompt, is_fast=True, retries=3)
        if optimized and "title" in optimized:
            metadata["title"] = optimized["title"]
            metadata["description"] = optimized["description"]
            if isinstance(optimized.get("tags"), list):
                metadata["tags"] = optimized["tags"]
            metadata["algorithm_optimized"] = True
            log.success("Metadata optimized for algorithm successfully.")
    except Exception as e:
        log.warning(f"Failed to optimize metadata for algorithm: {e}")
        metadata["algorithm_optimized"] = False

    return metadata
