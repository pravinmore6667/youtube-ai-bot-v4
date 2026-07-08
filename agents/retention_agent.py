import asyncio
from router.ai_router import ask
from utils.logger import get_logger

log = get_logger("RetentionAgent")

async def optimize_retention(script: str) -> str:
    """
    Deep Retention Optimization:
    Programmatically inserts curiosity loops and pattern interrupts every ~75 words (20-40 sec).
    Detects boring segments, improves pacing dynamically, adds emotional
    transitions, and dopamine spikes using AI.
    """
    if "[Optimized for Retention]" in script:
        return script

    log.info("Applying deep retention optimization to script...")

    # 1. Programmatically insert structural tags based on word count
    words = script.split()
    interval = 75 # roughly 20-40 seconds of speech depending on pacing
    structured_script = []

    for i in range(0, len(words), interval):
        chunk = words[i:i+interval]
        structured_script.append(" ".join(chunk))
        if i + interval < len(words):
            # Alternate between Curiosity Loop and Pattern Interrupt
            if (i // interval) % 2 == 0:
                structured_script.append("\n\n[Pattern Interrupt]\n\n")
            else:
                structured_script.append("\n\n[Curiosity Loop]\n\n")

    base_script = "".join(structured_script)

    # 2. Use AI to refine and rewrite around those programmatic tags
    prompt = f"""
You are a YouTube Retention Optimization Engine.
Your task is to deeply rewrite the following script to maximize watch time, session duration, and replay value.
We have pre-inserted [Pattern Interrupt] and [Curiosity Loop] markers to ensure correct pacing.

Apply the following retention strategies around these markers:
1. Ensure the "curiosity loops" tease a massive reveal for later.
2. Ensure the "[Pattern Interrupt]" sections have high visual/audio pacing.
3. Enhance emotional transitions between points.
4. Add dopamine spikes (exciting phrasing, high energy words).
5. Remove any boring, generic, or robotic fluff.

Do not remove the bracketed tags. Do not output any reasoning or conversational text. Output ONLY the optimized script.

Script to optimize:
{base_script}
"""
    try:
        optimized = await ask(prompt, is_fast=False)
        return "[Optimized for Retention]\n" + optimized.strip()
    except Exception as e:
        log.warning(f"Retention optimization failed, using programmatic script. Error: {e}")
        return "[Optimized for Retention]\n" + base_script
