import asyncio
from typing import Dict, Any

from router.ai_router import ask

async def optimize_for_shorts(script: str, video_data: Dict[str, Any]) -> str:
    """
    1-second hook optimization, replay-loop ending, mobile-first editing,
    dynamic subtitles, and fast pacing specifically for short-form content.
    """
    if "[Shorts Hook]" in script:
        return script

    prompt = f"""
You are an Enterprise Short-Form Video (TikTok/Reels/Shorts) Optimization Engine.
Your task is to take the following script and optimize it exclusively for mobile, high-retention short-form delivery.

CRITICAL REQUIREMENTS:
1. Start with an extremely punchy 1-second hook. Add the marker [1-Second Hook] at the very beginning.
2. Insert structural markers for [Dynamic Subtitles] at key high-energy moments.
3. Insert [Fast Pacing] markers where the editing needs to speed up.
4. End the script with a seamless transition back into the beginning. Add the marker [Replay Loop Ending] at the end.
5. Keep the total word count under 180 words (roughly 60 seconds).

Do not output any conversational text. Return ONLY the optimized script containing the required markers.

Script to optimize:
{script}
"""
    try:
        optimized = await ask(prompt, is_fast=True)
        return optimized.strip()
    except Exception:
        return "[1-Second Hook]\n" + script + "\n[Replay Loop Ending]"
