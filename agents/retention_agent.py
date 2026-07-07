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
Your task is to deeply rewrite the following script to maximize watch time, session duration, and replay value.
Apply the following retention strategies:
1. Insert "curiosity loops" (e.g., teasing a massive reveal for later in the video).
2. Enhance emotional transitions between points.
3. Add dopamine spikes (exciting phrasing, high energy words).
4. Remove any boring, generic, or robotic fluff.

Do not output any reasoning or conversational text. Output ONLY the optimized script.

Script to optimize:
{script}
"""
    log.info("Applying deep retention optimization to script...")
    try:
        optimized = await ask(prompt, is_fast=False)

        # Programmatically insert Curiosity Loop and Pattern Interrupt
        # An average speaking rate is 150 words per minute.
        # 20-40 seconds is about 50-100 words. Let's aim for every 75 words.

        words = optimized.strip().split()
        interval = 75

        optimized_with_tags = []
        for i, word in enumerate(words):
            optimized_with_tags.append(word)
            if (i + 1) % interval == 0 and i < len(words) - 10:
                # Alternate between pattern interrupt and curiosity loop
                if (i // interval) % 2 == 0:
                    optimized_with_tags.append("\n[Pattern Interrupt]\n")
                else:
                    optimized_with_tags.append("\n[Curiosity Loop]\n")

        final_script = " ".join(optimized_with_tags).replace(" \n[", "\n[").replace("]\n ", "]\n")

        return "[Optimized for Retention]\n" + final_script
    except Exception as e:
        log.warning(f"Retention optimization failed, using original script. Error: {e}")
        return script
