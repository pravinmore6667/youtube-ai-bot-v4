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
You are a YouTube Shorts Editing & Script Engine.
Your task is to take the following script and rewrite it specifically for short-form content (under 60 seconds).
You must implement:
1. A powerful 1-second hook at the very beginning to stop the scroll.
2. Fast pacing with concise sentences.
3. Instructions for mobile-first editing and dynamic subtitles (e.g. "[Pop-up text: WAIT FOR IT]").
4. A replay-loop ending (the final sentence should flow perfectly into the hook).

Do not output any reasoning or conversational text. Output ONLY the rewritten shorts script.

Script to rewrite:
{script}
"""
    log.info("Optimizing script for YouTube Shorts...")
    try:
        optimized = await ask(prompt, is_fast=True)
        return "[Shorts Hook]\n" + optimized.strip() + "\n[Replay Loop Ending]"
    except Exception as e:
        log.warning(f"Shorts optimization failed: {e}. Falling back to default appending.")
        return "[Shorts Hook]\n" + script + "\n[Replay Loop Ending]"
