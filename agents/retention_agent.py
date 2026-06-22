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

    word_count = len(script.split())
    estimated_seconds = word_count / 2.5 # approx 150 words per min
    expected_interrupts = max(1, int(estimated_seconds / 30))

    prompt = f"""
You are a YouTube Retention Optimization Engine.
Your task is to deeply rewrite the following script to maximize watch time, session duration, and viewer retention.
Apply the following retention strategies:
1. Insert "curiosity loops" (e.g., teasing a massive reveal for later in the video).
2. Detect boring segments and dynamically improve pacing by adding engagement triggers.
3. Insert exactly {expected_interrupts} "[Pattern Interrupt]" tags spaced out evenly (about every 20-40 seconds of speaking time).
4. Enhance emotional transitions between points.
5. Add dopamine spikes (exciting phrasing, high energy words).
6. Remove any boring, generic, or robotic fluff.

Do not output any reasoning or conversational text. Output ONLY the optimized script.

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
