import asyncio
from typing import Dict, Any
from router.ai_router import ask_json

async def optimize_for_algorithm(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deeply optimize CTR, Retention, Session duration, Replay value,
    Returning viewers, and Subscriber conversion for the YouTube Algorithm.
    """
    if metadata.get("algorithm_optimized"):
        return metadata

    prompt = f"""
You are an Enterprise YouTube Algorithm Optimization Engine.
Your task is to rewrite the video title, description, and tags to deeply optimize for CTR, Retention, Session Duration, Replay Value, Returning Viewers, and Subscriber Conversion.

Current Metadata:
Title: {metadata.get('title')}
Description: {metadata.get('description')}
Tags: {metadata.get('tags')}

Apply the following optimization rules:
1. Title: Maximize CTR. It must be highly clickable, emotionally resonant, and under 65 characters.
2. Description: Optimize for search ranking and subscriber conversion. The first two lines must immediately hook the viewer and naturally compel them to subscribe and keep watching.
3. Tags: Provide high-volume, highly relevant tags that feed into viewer session duration patterns.

Return a strict JSON object with the optimized values:
{{
  "title": str (max 65 chars, highly clickable, emotionally engaging),
  "description": str (SEO optimized, engaging first 2 lines, conversion-focused),
  "tags": [str] (list of high volume tags)
}}
"""
    try:
        optimized = await ask_json(prompt, is_fast=True)
        if optimized and "title" in optimized:
            metadata["title"] = optimized["title"]
            metadata["description"] = optimized["description"]
            if isinstance(optimized.get("tags"), list):
                metadata["tags"] = optimized["tags"]
            metadata["algorithm_optimized"] = True
    except Exception:
        # If parsing fails, fall back to simple appends
        metadata["algorithm_optimized"] = True
        if "tags" in metadata:
            metadata["tags"].extend(["viral", "trending", "must watch"])

    return metadata
