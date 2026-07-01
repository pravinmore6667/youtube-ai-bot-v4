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
You are a Humanization Speech Engine for Text-to-Speech (TTS).
Your task is to take the following script and insert highly natural speech patterns to completely eliminate any robotic tone.
You MUST:
1. Insert natural pauses using punctuation like ellipses (...) or em-dashes (—).
2. Add emotional emphasis (e.g., italicized words or exclamation points).
3. Introduce imperfect speech rhythms and minor filler words (like "well,", "you see,", "look,").
4. Enhance the overall storytelling flow.

Do not output any reasoning or conversational text. Output ONLY the fully humanized script.

Script to humanize:
{script}
"""
    try:
        humanized = await ask(prompt, is_fast=False)
        return "[Humanized]\n" + humanized.strip()
    except Exception:
        return script
