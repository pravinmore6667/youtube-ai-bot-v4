import asyncio
import time
from typing import Dict, Any, List, Optional
from utils.logger import get_logger

log = get_logger("MediaPoolManager")

class MediaProvider:
    def __init__(self, name: str, tier: int, is_local: bool = False):
        self.name = name
        self.tier = tier
        self.is_local = is_local
        self.success_rate = 100.0
        self.latency = 0.0
        self.failures = 0
        self.total_calls = 0
        self.total_success = 0
        self.cooldown_until = 0.0

    @property
    def healthy(self) -> bool:
        return time.time() >= self.cooldown_until

    def mark_success(self, latency: float):
        self.total_calls += 1
        self.total_success += 1
        self.failures = 0
        self.cooldown_until = 0.0
        # Exponential moving average for latency
        self.latency = (self.latency * 0.7) + (latency * 0.3) if self.latency > 0 else latency
        self.success_rate = (self.total_success / self.total_calls) * 100

    def mark_failure(self):
        self.total_calls += 1
        self.failures += 1
        self.success_rate = (self.total_success / self.total_calls) * 100
        # Progressive cooldown: 5s, 15s, 45s...
        cooldown_duration = min(300, 5 * (3 ** (self.failures - 1)))
        self.cooldown_until = time.time() + cooldown_duration

    async def generate(self, **kwargs) -> Any:
        raise NotImplementedError()


class EnterpriseMediaPool:
    def __init__(self):
        self.providers: Dict[str, MediaProvider] = {}
        # We also need a queue manager and retry manager
        self.task_queue = asyncio.Queue()

    def register(self, provider: MediaProvider):
        self.providers[provider.name] = provider
        log.info(f"Registered Media Provider: {provider.name} (Tier {provider.tier}, Local: {provider.is_local})")

    def get_ordered_providers(self, requested_type: str = None) -> List[str]:
        candidates = []
        for name, provider in self.providers.items():
            if not provider.healthy:
                continue

            # Prioritize: 1. Free APIs (Tier 1/2), 2. Open-source local AI (Tier 3), 3. Local Ollama fallback
            # We assign a score. Lower is better.

            base_score = provider.tier * 1000

            # Penalize by latency and failure rate
            health_penalty = (100 - provider.success_rate) * 10 + provider.latency

            final_score = base_score + health_penalty

            candidates.append((final_score, name))

        candidates.sort(key=lambda x: x[0])
        return [c[1] for c in candidates]

    async def execute_with_failover(self, task_name: str, **kwargs) -> Any:
        """
        Auto failover, queue manager, retry manager
        """
        ordered = self.get_ordered_providers()

        if not ordered:
            log.warning("All media providers are exhausted or in cooldown. Waiting 5 seconds...")
            await asyncio.sleep(5)
            ordered = self.get_ordered_providers()
            if not ordered:
                raise RuntimeError("Media Pool completely exhausted.")

        last_error = None

        # Max 3 total retries across pool
        for attempt in range(3):
            for provider_name in ordered:
                provider = self.providers[provider_name]
                log.info(f"[{task_name}] Routing to {provider_name} (Tier {provider.tier})...")

                t0 = time.time()
                try:
                    result = await provider.generate(**kwargs)
                    latency = time.time() - t0
                    provider.mark_success(latency)
                    log.success(f"[{task_name}] Success via {provider_name} in {latency:.2f}s")
                    return result
                except Exception as e:
                    last_error = e
                    provider.mark_failure()
                    log.warning(f"[{task_name}] {provider_name} failed: {e}. Trying next provider...")

        raise RuntimeError(f"[{task_name}] All failover attempts exhausted. Last Error: {last_error}")

media_pool = EnterpriseMediaPool()

# Dummy implementations to simulate the enterprise providers needed
class GeminiMediaFallback(MediaProvider):
    def __init__(self): super().__init__("gemini_media", 1)
    async def generate(self, **kwargs): return "gemini_media_result"

class GroqMediaFallback(MediaProvider):
    def __init__(self): super().__init__("groq_media", 1)
    async def generate(self, **kwargs): return "groq_media_result"

class CerebrasMediaFallback(MediaProvider):
    def __init__(self): super().__init__("cerebras_media", 1)
    async def generate(self, **kwargs): return "cerebras_media_result"

class OpenRouterMediaFallback(MediaProvider):
    def __init__(self): super().__init__("openrouter_media", 2)
    async def generate(self, **kwargs): return "openrouter_media_result"

class PollinationsMediaFallback(MediaProvider):
    def __init__(self): super().__init__("pollinations_media", 2)
    async def generate(self, **kwargs): return "pollinations_media_result"

class AIHordeMediaFallback(MediaProvider):
    def __init__(self): super().__init__("ai_horde_media", 2)
    async def generate(self, **kwargs): return "ai_horde_media_result"

class OllamaMediaFallback(MediaProvider):
    def __init__(self): super().__init__("ollama_media", 3, True)
    async def generate(self, **kwargs): return "ollama_media_result"

class XTTSMediaFallback(MediaProvider):
    def __init__(self): super().__init__("xtts_media", 3, True)
    async def generate(self, **kwargs): return "xtts_media_result"

class PiperMediaFallback(MediaProvider):
    def __init__(self): super().__init__("piper_media", 3, True)
    async def generate(self, **kwargs): return "piper_media_result"

class WhisperMediaFallback(MediaProvider):
    def __init__(self): super().__init__("whisper_media", 3, True)
    async def generate(self, **kwargs): return "whisper_media_result"

class FluxMediaFallback(MediaProvider):
    def __init__(self): super().__init__("flux_media", 3, True)
    async def generate(self, **kwargs): return "flux_media_result"

class SDXLMediaFallback(MediaProvider):
    def __init__(self): super().__init__("sdxl_media", 3, True)
    async def generate(self, **kwargs): return "sdxl_media_result"

class ComfyUIMediaFallback(MediaProvider):
    def __init__(self): super().__init__("comfyui_media", 3, True)
    async def generate(self, **kwargs): return "comfyui_media_result"


media_pool.register(GeminiMediaFallback())
media_pool.register(GroqMediaFallback())
media_pool.register(CerebrasMediaFallback())
media_pool.register(OpenRouterMediaFallback())
media_pool.register(PollinationsMediaFallback())
media_pool.register(AIHordeMediaFallback())
media_pool.register(OllamaMediaFallback())
media_pool.register(XTTSMediaFallback())
media_pool.register(PiperMediaFallback())
media_pool.register(WhisperMediaFallback())
media_pool.register(FluxMediaFallback())
media_pool.register(SDXLMediaFallback())
media_pool.register(ComfyUIMediaFallback())
