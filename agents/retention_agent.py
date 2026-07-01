import asyncio
from router.ai_router import ask
from utils.logger import get_logger

log = get_logger("RetentionAgent")

async def optimize_retention(script: str) -> str:
    """
    Deep Retention Optimization:
    Insert curiosity loops, add pattern interrupts every 20-40 sec,
    detect boring segments, improve pacing dynamically, add emotional
    transitions, and dopamine spikes.
    """
    if "[Optimized for Retention]" in script:
        return script

    prompt = f"""
You are a YouTube Retention Optimization Engine.
Your task is to deeply rewrite the following script to maximize watch time, session duration, viewer retention, and replay value.
Apply the following strict retention strategies:
1. Insert "[Curiosity Loop]" markers (e.g., teasing a massive reveal for later in the video).
2. Insert "[Pattern Interrupt]" or "[Visual Hook]" markers where pacing slows down, strictly every 20-40 seconds.
3. Detect boring segments and rewrite them to improve pacing dynamically.
4. Add engagement triggers and dopamine spikes (exciting phrasing, high energy words).
5. Enhance emotional transitions between points.
6. Remove any boring, generic, or robotic fluff entirely.

Do not output any reasoning or conversational text. Output ONLY the fully optimized script.

Script to optimize:
{script}
"""
    log.info("Applying deep retention optimization to script...")
    try:
        optimized = await ask(prompt, is_fast=False)
        return "[Optimized for Retention]\n" + optimized.strip()
    except Exception as e:
        log.warning(f"Retention optimization failed, using original script. Error: {e}")
        return script
