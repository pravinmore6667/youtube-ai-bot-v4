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
Your task is to aggressively inject natural human speech patterns, storytelling enhancements, and emotional emphasis into the script.
You MUST:
1. Apply natural human speech pacing.
2. Inject emotional emphasis where appropriate.
3. Insert natural pauses explicitly using punctuation like ellipses (...) or em-dashes (—).
4. Introduce imperfect speech rhythm and minor filler words (e.g., "well,", "look,", "you see,").
5. Enhance overall storytelling to ensure the output is NEVER robotic.

Do not output any reasoning or conversational text. Output ONLY the humanized script.

Script to humanize:
{script}
"""
    try:
        humanized = await ask(prompt, is_fast=False)
        return "[Humanized]\n" + humanized.strip()
    except Exception:
        return script
