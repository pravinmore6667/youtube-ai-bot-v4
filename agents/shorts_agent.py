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

    prompt = f"""
You are an expert Short-Form Content Producer (TikTok/YouTube Shorts).
Your task is to take the following script and optimize it strictly for vertical, short-form consumption.

You must follow these rules:
1. Ensure the first sentence is a hard-hitting, 1-second hook that immediately grabs attention.
2. Structure the ending to form a "replay loop", meaning the final sentence naturally leads back into the opening hook.
3. Keep sentences extremely short and punchy for fast pacing and dynamic subtitles.
4. Keep the total length under 150 words to fit within 60 seconds.

Return ONLY the optimized script.

Original Script:
{script}
"""
    log.info("Optimizing script for short-form format...")
    try:
        optimized = await ask(prompt, is_fast=False)
        return f"[1-Second Hook]\n{optimized}\n[Replay Loop Ending]"
    except Exception as e:
        log.warning(f"Failed to optimize for shorts: {e}. Falling back to basic formatting.")
        return "[1-Second Hook]\n" + script + "\n[Replay Loop Ending]"
