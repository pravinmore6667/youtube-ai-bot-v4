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
You are an Enterprise YouTube Retention Optimization Engine.
Your task is to deeply rewrite the following script to maximize watch time, session duration, viewer retention, and replay value.
Apply the following strict retention strategies explicitly:
1. Insert explicit "[Curiosity Loop]" markers teasing massive reveals for later in the video to keep viewers watching.
2. Insert explicit "[Pattern Interrupt]" markers exactly every 20-40 seconds where pacing might slow down to re-engage the viewer.
3. Detect and completely rewrite or remove any boring, generic, or robotic segments.
4. Improve pacing dynamically by varying sentence lengths and structure.
5. Add explicit engagement triggers and dopamine spikes (exciting phrasing, high energy words, rhetorical questions).

Do not output any reasoning or conversational text. Output ONLY the optimized script containing these markers.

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
