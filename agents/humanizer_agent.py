import asyncio
import random
import re
from router.ai_router import ask
from utils.logger import get_logger

log = get_logger("HumanizerAgent")

async def humanize_script(script: str) -> str:
    """
    Apply human speech pacing, emotional emphasis, natural pauses,
    imperfect speech rhythm, and storytelling enhancement.
    Uses programmatic injection of punctuation to force TTS pauses.
    """
    if "[Humanized]" in script:
        return script

    log.info("Applying programmatic humanization to script...")

    # 1. Programmatically inject human speech patterns (ellipses, em-dashes)
    sentences = re.split(r'(?<=[.!?]) +', script)
    humanized_sentences = []

    fillers = ["well,", "you see,", "now,", "look,", "here's the thing—"]

    for i, sentence in enumerate(sentences):
        # Occasionally add a filler word at the start of a sentence
        if i > 0 and random.random() < 0.15:
            sentence = random.choice(fillers) + " " + sentence.lower() if sentence[0].isupper() else sentence

        # Occasionally replace commas with ellipses for natural trailing thoughts
        if "," in sentence and random.random() < 0.3:
            sentence = sentence.replace(",", "...", 1)

        # Add em-dashes for dramatic pauses before important words (approximated by length)
        words = sentence.split()
        if len(words) > 8 and random.random() < 0.2:
            insert_idx = len(words) - 3
            words[insert_idx] = "— " + words[insert_idx]
            sentence = " ".join(words)

        humanized_sentences.append(sentence)

    programmatic_script = " ".join(humanized_sentences)

    # 2. Use AI to refine the programmatic result
    prompt = f"""
You are a Humanization Speech Engine for Text-to-Speech (TTS).
Your task is to take the following script and ensure the natural speech patterns, ellipses (...), and em-dashes (—) flow perfectly to force the TTS engine to pause naturally.

Enhance storytelling and emotional emphasis where appropriate, without removing the injected pauses.

Do not output any reasoning or conversational text. Output ONLY the humanized script.

Script to humanize:
{programmatic_script}
"""
    try:
        humanized = await ask(prompt, is_fast=False)
        return "[Humanized]\n" + humanized.strip()
    except Exception as e:
        log.warning(f"AI humanization failed, using programmatic humanization. Error: {e}")
        return "[Humanized]\n" + programmatic_script
