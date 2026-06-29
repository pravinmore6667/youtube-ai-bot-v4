import asyncio
import time
from typing import List, Dict, Any, Optional
from utils.logger import get_logger

log = get_logger("MediaPoolManager")

class MediaPoolManager:
    """
    Enterprise Multi-Provider Media Pool.
    Handles queue routing, provider scoring, health checking, and automatic failover retries.
    Prioritizes free APIs, open-source local AI, and Ollama fallback.
    """
    def __init__(self):
        self.providers = [
            "Gemini", "Groq", "Cerebras", "OpenRouter", "Pollinations",
            "AI Horde", "Ollama", "XTTS", "Piper", "Whisper", "Flux", "SDXL", "ComfyUI"
        ]

        self.provider_scores = {p: 100 for p in self.providers}
        self.health_status = {p: True for p in self.providers}
        self.provider_types = {
            "Gemini": "Free API",
            "Groq": "Free API",
            "Cerebras": "Free API",
            "OpenRouter": "Free API",
            "Pollinations": "Free API",
            "AI Horde": "Open-source local AI",
            "Ollama": "Local Ollama fallback",
            "XTTS": "Open-source local AI",
            "Piper": "Open-source local AI",
            "Whisper": "Open-source local AI",
            "Flux": "Open-source local AI",
            "SDXL": "Open-source local AI",
            "ComfyUI": "Open-source local AI"
        }

        self.queue = asyncio.Queue()

    async def _health_checker_loop(self):
        """Background health checker for providers."""
        while True:
            for p in self.providers:
                if self.provider_scores[p] < 50:
                    self.health_status[p] = False
                else:
                    self.health_status[p] = True
            await asyncio.sleep(60)

    def get_best_provider(self, required_type: Optional[str] = None) -> Optional[str]:
        """Get best provider based on scoring, health and priority."""
        available = [p for p in self.providers if self.health_status[p]]

        if not available:
            return None

        def priority_score(provider):
            ptype = self.provider_types.get(provider, "")
            score = self.provider_scores[provider]
            if ptype == "Free API":
                return score + 1000
            elif ptype == "Open-source local AI":
                return score + 500
            elif ptype == "Local Ollama fallback":
                return score + 100
            return score

        available.sort(key=priority_score, reverse=True)
        return available[0]

    async def execute_task(self, task: callable, *args, **kwargs):
        """Queue manager and retry manager with auto failover."""
        await self.queue.put((task, args, kwargs))
        return await self._process_queue()

    async def _process_queue(self):
        task, args, kwargs = await self.queue.get()
        max_retries = 3

        provider = self.get_best_provider()
        if not provider:
            log.error("No healthy providers available.")
            raise RuntimeError("No healthy providers available in media pool.")

        for attempt in range(max_retries):
            try:
                log.info(f"Executing task with {provider} (Attempt {attempt+1}/{max_retries})")
                result = await task(provider, *args, **kwargs)
                self.provider_scores[provider] = min(100, self.provider_scores[provider] + 5)
                self.queue.task_done()
                return result
            except Exception as e:
                log.warning(f"Provider {provider} failed: {e}")
                self.provider_scores[provider] -= 20
                self.health_status[provider] = False

                provider = self.get_best_provider()
                if not provider:
                    log.error("All fallback providers exhausted.")
                    raise RuntimeError("All providers failed during auto failover.")

        self.queue.task_done()
        raise RuntimeError("Max retries exceeded.")

media_pool = MediaPoolManager()
