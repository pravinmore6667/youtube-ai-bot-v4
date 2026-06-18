import asyncio
from router.ai_router import ask

async def humanize_script(script: str) -> str:
    """
    Apply human speech pacing, emotional emphasis, natural pauses,
    imperfect speech rhythm, and storytelling enhancement.
    Avoids robotic outputs for TTS processing.
    """
    if "[Humanized]" in script:
        return script

    prompt = f"""
You are an Enterprise Humanization Speech Engine for Text-to-Speech (TTS).
Your task is to take the following script and aggressively inject natural human speech patterns, storytelling enhancements, and emotional emphasis.

CRITICAL INSTRUCTIONS:
1. Insert imperfect speech rhythms using strategic punctuation (ellipses "...", em-dashes "—").
2. Insert natural pauses between major thoughts to force the TTS engine to breathe.
3. Use emphasis words naturally ("Look", "Listen", "Here's the thing").
4. STRICTLY FORBIDDEN: Do not output any generic, robotic phrasing (e.g., "In today's fast-paced world", "Welcome to another video"). Rewrite these entirely if found.
5. Add minor filler words where it sounds conversational (like "well,", "you see,").

Do not output any reasoning or conversational text. Output ONLY the humanized script.

Script to humanize:
{script}
"""
    try:
        humanized = await ask(prompt, is_fast=False)
        return "[Humanized]\n" + humanized.strip()
    except Exception:
        return script
