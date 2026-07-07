import asyncio
import re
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
Your task is to take the following script and rewrite it to sound like natural, imperfect human speech.
Use minor filler words (like "well,", "you see,").

Do not output any reasoning or conversational text. Output ONLY the humanized script.

Script to humanize:
{script}
"""
    try:
        humanized = await ask(prompt, is_fast=False)

        # Aggressively inject punctuation for TTS pauses programmatically
        sentences = re.split(r'(?<=[.!?]) +', humanized.strip())

        processed_sentences = []
        for i, sentence in enumerate(sentences):
            # Inject ellipses or em-dashes at natural boundaries (commas, or long sentences)
            if "," in sentence and len(sentence) > 30:
                parts = sentence.split(",", 1)
                # Randomly choose between ... and — for pauses
                separator = "..." if i % 2 == 0 else "—"
                sentence = parts[0] + separator + parts[1]
            processed_sentences.append(sentence)

        final_script = " ".join(processed_sentences)

        return "[Humanized]\n" + final_script
    except Exception:
        return script
