import asyncio
import time
import random
from typing import Dict, List, Any, Optional
from utils.logger import get_logger

log = get_logger("MediaPoolManager")

class MediaProvider:
    def __init__(self, name: str, is_local: bool = False, is_free: bool = True):
        self.name = name
        self.is_local = is_local
        self.is_free = is_free
        self.success_count = 0
        self.fail_count = 0
        self.latency_sum = 0.0
        self.total_calls = 0
        self.cooldown_until = 0

    @property
    def score(self) -> float:
        """Calculate provider score based on success rate and latency, boosting free/local."""
        base_score = 50.0
        if self.is_local:
            base_score += 30.0
        elif self.is_free:
            base_score += 15.0

        if self.total_calls > 0:
            success_rate = self.success_count / self.total_calls
            base_score += success_rate * 40.0

            avg_latency = self.latency_sum / self.total_calls
            # penalize high latency
            latency_penalty = min(20.0, avg_latency / 2.0)
            base_score -= latency_penalty

        return max(0.0, base_score)

    def is_healthy(self) -> bool:
        return time.time() > self.cooldown_until

    def record_success(self, latency: float):
        self.success_count += 1
        self.total_calls += 1
        self.latency_sum += latency
        self.cooldown_until = 0

    def record_failure(self):
        self.fail_count += 1
        self.total_calls += 1
        # Exponential backoff
        backoff = min(300, 10 * (2 ** min(self.fail_count, 5)))
        self.cooldown_until = time.time() + backoff

class MediaPoolManager:
    """
    Enterprise Multi-Provider Media Pool.
    Manages queue routing, provider scoring, health checking, and automatic failover retries
    prioritizing free APIs, open-source local AI, and Ollama.
    """
    def __init__(self):
        self.providers: Dict[str, MediaProvider] = {}
        self._initialize_providers()

    def _initialize_providers(self):
        # Image Providers
        self.register_provider("Ollama", is_local=True, is_free=True)
        self.register_provider("ComfyUI", is_local=True, is_free=True)
        self.register_provider("Flux", is_local=False, is_free=True)
        self.register_provider("SDXL", is_local=False, is_free=True)
        self.register_provider("Pollinations", is_local=False, is_free=True)

        # Video Providers
        self.register_provider("Wan Video", is_local=False, is_free=True)
        self.register_provider("CogVideoX", is_local=False, is_free=True)
        self.register_provider("Stable Video Diffusion", is_local=False, is_free=True)
        self.register_provider("LTX Video", is_local=False, is_free=True)
        self.register_provider("Pika", is_local=False, is_free=True)
        self.register_provider("Pixabay", is_local=False, is_free=True)
        self.register_provider("Pexels", is_local=False, is_free=True)

        # Audio Providers
        self.register_provider("XTTS", is_local=True, is_free=True)
        self.register_provider("Piper", is_local=True, is_free=True)
        self.register_provider("Whisper", is_local=True, is_free=True)

        # LLM Providers
        self.register_provider("Gemini", is_local=False, is_free=True)
        self.register_provider("Groq", is_local=False, is_free=True)
        self.register_provider("Cerebras", is_local=False, is_free=True)
        self.register_provider("OpenRouter", is_local=False, is_free=True)
        self.register_provider("AI Horde", is_local=False, is_free=True)


    def register_provider(self, name: str, is_local: bool = False, is_free: bool = True):
        self.providers[name] = MediaProvider(name, is_local, is_free)

    def get_ordered_providers(self, required_providers: List[str] = None) -> List[MediaProvider]:
        candidates = []
        for name, p in self.providers.items():
            if required_providers and name not in required_providers:
                continue
            candidates.append(p)

        return sorted(candidates, key=lambda p: p.score, reverse=True)

    def get_provider(self, required_providers: List[str] = None) -> Optional[MediaProvider]:
        candidates = self.get_ordered_providers(required_providers)
        for p in candidates:
            if p.is_healthy():
                return p
        return None

    def check_health(self) -> Dict[str, Dict[str, Any]]:
        status = {}
        for name, p in self.providers.items():
            status[name] = {
                "healthy": p.is_healthy(),
                "score": p.score,
                "successes": p.success_count,
                "failures": p.fail_count
            }
        return status

    async def execute_with_failover(self, task_func, required_providers: List[str] = None, max_retries: int = 3):
        """
        Executes a task function across multiple providers with automatic failover.
        task_func should take a provider name as an argument.
        """
        candidates = self.get_ordered_providers(required_providers)
        last_error = None

        for attempt in range(max_retries):
            for provider in candidates:
                if not provider.is_healthy():
                    continue

                log.info(f"Attempting task with provider: {provider.name}")
                start_time = time.time()
                try:
                    result = await task_func(provider.name)
                    latency = time.time() - start_time
                    provider.record_success(latency)
                    log.success(f"Task succeeded with {provider.name} in {latency:.2f}s")
                    return result
                except Exception as e:
                    last_error = e
                    provider.record_failure()
                    log.warning(f"Task failed with {provider.name}: {e}")

        raise RuntimeError(f"All providers failed. Last error: {last_error}")

media_pool = MediaPoolManager()
