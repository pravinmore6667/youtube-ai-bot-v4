import asyncio
from typing import Dict, Any

async def optimize_for_shorts(script: str, video_data: Dict[str, Any]) -> str:
    """
    1-second hook optimization, replay-loop ending, mobile-first editing,
    dynamic subtitles, and fast pacing specifically for short-form content.
    """
    from router.ai_router import ask

    if "[1-Second Hook]" in script:
        return script

    prompt = f"""
You are a Shorts Specialization Engine.
Your task is to take the following script and optimize it for short-form content (under 60 seconds).
Apply the following rules:
1. Start the script with a `[1-Second Hook]` tag followed by a highly engaging visual or verbal hook.
2. End the script with a `[Replay Loop Ending]` tag explicitly, making the end connect seamlessly to the beginning.
3. Optimize for mobile-first editing and very fast pacing (insert tags like `[Fast Cut]`).
4. Include `[Dynamic Subtitles]` where emphasis is needed.

Output ONLY the optimized script. Do not output any conversational text.

Original Script:
{script}
"""
    try:
        optimized = await ask(prompt, is_fast=False)
        return optimized.strip()
    except Exception:
        return "[1-Second Hook]\n" + script + "\n[Replay Loop Ending]"
