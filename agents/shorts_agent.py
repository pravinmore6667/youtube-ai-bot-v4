import asyncio
from typing import Dict, Any

from router.ai_router import ask
from utils.logger import get_logger

log = get_logger("ShortsAgent")

async def optimize_for_shorts(script: str, video_data: Dict[str, Any]) -> str:
    """
    1-second hook optimization, replay-loop ending, mobile-first editing,
    dynamic subtitles, and fast pacing specifically for short-form content.
    """
    if "[1-Second Hook]" in script:
        return script

    prompt = f"""
You are an Enterprise YouTube Shorts Optimization Engine.
Rewrite the following script strictly for the YouTube Shorts format.
You MUST:
1. Ensure the first sentence is an incredibly strong, 1-second hook. Explicitly mark it with `[1-Second Hook]`.
2. Edit the script for mobile-first pacing (extremely fast, punchy, no fluff).
3. Insert dynamic subtitle emphasis cues where appropriate.
4. Ensure the script loops perfectly back to the beginning. Explicitly mark the ending with `[Replay Loop Ending]`.

Output ONLY the optimized script.

Original script:
{script}
"""
    log.info("Optimizing script for YouTube Shorts format...")
    try:
        optimized = await ask(prompt, is_fast=True)
        return optimized.strip()
    except Exception as e:
        log.warning(f"Shorts optimization failed: {e}")
        return "[1-Second Hook]\n" + script + "\n[Replay Loop Ending]"
