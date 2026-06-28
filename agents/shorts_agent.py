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
You are a YouTube Shorts Script Optimizer.
Rewrite the following script specifically for short-form content (under 60 seconds).
Apply the following strict rules:
1. Start with a "[1-Second Hook]" marker that grabs attention immediately.
2. End with a "[Replay Loop Ending]" marker designed to seamlessly loop back into the hook.
3. Optimize for fast pacing and mobile-first editing (short sentences, high energy).
4. Include markers for "[Dynamic Subtitles]" to signal text-on-screen moments.

Do not output any reasoning or conversational text. Output ONLY the optimized script.

Script to optimize:
{script}
"""
    log.info("Optimizing script for short-form content...")
    try:
        optimized = await ask(prompt, is_fast=True)
        return optimized.strip()
    except Exception as e:
        log.warning(f"Shorts optimization failed, returning basic fallback: {e}")
        return "[1-Second Hook]\n" + script + "\n[Replay Loop Ending]"
