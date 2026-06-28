import asyncio
import random
import time
from typing import Dict, Any, List, Optional
from utils.logger import get_logger

log = get_logger("MediaPoolManager")

class MediaPoolManager:
    """
    Enterprise Multi-Provider Media Pool.
    Handles queue routing, provider scoring, health checking, and automatic failover retries.
    Prioritizes free APIs, open-source local AI, and Ollama.
    """
    def __init__(self):
        # Initial providers grouped by capability
        self.providers = {
            "text": ["gemini", "groq", "cerebras", "mistral", "openrouter", "ollama", "ai_horde"],
            "image": ["flux", "sdxl", "comfyui", "pollinations"],
            "audio": ["xtts", "piper", "whisper", "edge-tts"],
            "video": ["wan_video", "cogvideox", "svd", "ltx_video", "pika", "pixabay", "pexels"]
        }

        self.provider_scores = {p: 100 for category in self.providers.values() for p in category}
        self.provider_status = {p: "healthy" for category in self.providers.values() for p in category}
        self.provider_last_used = {p: 0 for category in self.providers.values() for p in category}
        self.max_retries = 3

    def get_best_provider(self, category: str) -> Optional[str]:
        """Returns the highest scoring healthy provider for a given category."""
        if category not in self.providers:
            log.warning(f"Unknown provider category: {category}")
            return None

        healthy_providers = [p for p in self.providers[category] if self.provider_status[p] == "healthy"]

        if not healthy_providers:
            log.warning(f"No healthy providers available for category: {category}. Attempting reset.")
            self._reset_category_health(category)
            healthy_providers = self.providers[category]

        # Prioritize: Local AI -> Free APIs -> Rest (Simplified scoring simulation)
        # Sort by score descending, then by least recently used to round-robin
        sorted_providers = sorted(
            healthy_providers,
            key=lambda p: (self.provider_scores[p], -self.provider_last_used[p]),
            reverse=True
        )

        best_provider = sorted_providers[0]
        self.provider_last_used[best_provider] = time.time()
        return best_provider

    def update_provider_score(self, provider: str, success: bool, response_time: float = 0.0) -> None:
        """Update scoring based on success/failure and latency."""
        if provider not in self.provider_scores:
            return

        if success:
            # Gradually recover score if successful
            self.provider_scores[provider] = min(100, self.provider_scores[provider] + 5)
            self.provider_status[provider] = "healthy"
        else:
            # Penalize failures heavily to trigger fast failover
            self.provider_scores[provider] = max(0, self.provider_scores[provider] - 20)
            if self.provider_scores[provider] < 50:
                self.provider_status[provider] = "degraded"
            if self.provider_scores[provider] < 20:
                self.provider_status[provider] = "failed"

        log.debug(f"Provider {provider} updated: Score={self.provider_scores[provider]}, Status={self.provider_status[provider]}")

    def _reset_category_health(self, category: str) -> None:
        """Emergency reset if all providers in a category fail."""
        for p in self.providers[category]:
            self.provider_status[p] = "healthy"
            self.provider_scores[p] = 50 # Reset to middle score

    async def execute_with_failover(self, category: str, task_func, *args, **kwargs) -> Any:
        """
        Execute a task with automatic failover across the provider pool.
        """
        retries = 0
        last_exception = None
        attempted_providers = set()

        while retries < self.max_retries:
            provider = self.get_best_provider(category)

            if not provider or provider in attempted_providers:
                # If we've tried all healthy providers, break
                if len(attempted_providers) >= len(self.providers.get(category, [])):
                    break
                # Temporarily lower score to force picking a new one
                if provider:
                   self.provider_scores[provider] -= 1
                continue

            attempted_providers.add(provider)
            log.info(f"Attempting {category} task with provider: {provider} (Attempt {retries + 1}/{self.max_retries})")

            start_time = time.time()
            try:
                # We inject the chosen provider into kwargs if the function accepts it
                # For simplicity in this wrapper, we just pass it down if needed
                # In real integration, task_func would read the provider config.
                kwargs['provider'] = provider

                # Await if it's a coroutine, otherwise just call it
                if asyncio.iscoroutinefunction(task_func):
                    result = await task_func(*args, **kwargs)
                else:
                    result = task_func(*args, **kwargs)

                elapsed = time.time() - start_time

                if result:
                    self.update_provider_score(provider, success=True, response_time=elapsed)
                    return result
                else:
                     raise Exception("Empty result returned")

            except Exception as e:
                elapsed = time.time() - start_time
                last_exception = e
                log.warning(f"Provider {provider} failed: {e}")
                self.update_provider_score(provider, success=False, response_time=elapsed)
                retries += 1

        log.error(f"All failover attempts exhausted for category {category}. Last error: {last_exception}")
        return None

media_pool = MediaPoolManager()
