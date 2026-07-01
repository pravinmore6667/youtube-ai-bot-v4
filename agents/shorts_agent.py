import asyncio
from typing import Dict, Any

from router.ai_router import ask

async def optimize_for_shorts(script: str, video_data: Dict[str, Any]) -> str:
    """
    1-second hook optimization, replay-loop ending, mobile-first editing,
    dynamic subtitles, and fast pacing specifically for short-form content.
    """
    prompt = f"""
You are a YouTube Shorts Optimization Engine.
Rewrite the following script specifically for a high-retention Short (under 60 seconds).
You MUST:
1. Start with a highly engaging "[1-Second Hook]".
2. Maintain extremely fast pacing throughout.
3. Optimize the text to support dynamic, single-word or phrase-level mobile-first subtitles.
4. End the script with a "[Replay Loop Ending]" that naturally flows back into the hook.

Do not output reasoning or conversational text. Output ONLY the optimized Shorts script.

Original Script:
{script}
"""
    try:
        optimized = await ask(prompt, is_fast=True)
        return optimized.strip()
    except Exception:
        # Fallback to simple wrapping if AI fails
        return "[1-Second Hook]\n" + script + "\n[Replay Loop Ending]"
