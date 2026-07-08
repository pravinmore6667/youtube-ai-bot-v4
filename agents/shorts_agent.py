import asyncio
from typing import Dict, Any
from utils.logger import get_logger

log = get_logger("ShortsAgent")

async def optimize_for_shorts(script: str, video_data: Dict[str, Any]) -> str:
    """
    1-second hook optimization, replay-loop ending, mobile-first editing,
    dynamic subtitles, and fast pacing specifically for short-form content.
    """
    log.info("Optimizing script for YouTube Shorts format...")

    optimized = script

    if "[1-Second Hook]" not in optimized:
        # Grab the first sentence or first 15 words to act as the hook
        words = script.split()
        hook_text = " ".join(words[:15]) + "..."
        optimized = f"[1-Second Hook]\n{hook_text}\n\n" + optimized

    if "[Replay Loop Ending]" not in optimized:
        # In a real short, the ending perfectly leads back into the hook
        words = optimized.split()
        first_few_words = " ".join(words[2:7]) # Skip the tag
        optimized = optimized + f"\n\n[Replay Loop Ending]\n...and that's exactly why {first_few_words}"

    return optimized
