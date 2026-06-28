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
Your task is to aggressively inject natural human speech patterns into the following script.
Apply the following rules:
1. Emulate imperfect speech rhythm using strategic pauses with ellipses (...) and em-dashes (—).
2. Add emotional emphasis to critical words by capitalizing them or using exclamation marks where appropriate.
3. Incorporate natural storytelling enhancements (e.g., slight hesitations like "well...", "look...", or conversational transitions).
4. Ensure the pacing feels completely human, dynamic, and engaging, completely avoiding a robotic, uniform cadence.

Do not output any reasoning or conversational text. Output ONLY the humanized script.

Script to humanize:
{script}
"""
    try:
        humanized = await ask(prompt, is_fast=False)
        return "[Humanized]\n" + humanized.strip()
    except Exception:
        return script
