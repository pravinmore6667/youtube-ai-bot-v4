import asyncio
import time
import random
from typing import Dict, Any, List, Callable
from utils.logger import get_logger

log = get_logger("MediaPoolManager")

class MediaPoolManager:
    """
    Enterprise Multi-Provider Media Pool.
    Handles queue routing, provider scoring, health checking, and automatic failover retries.
    Prioritizes free APIs, open-source local AI, and Ollama.
    """
    def __init__(self):
        # 1. Free APIs, 2. Open-source local AI, 3. Local Ollama fallback
        self.providers = {
            "gemini": {"type": "llm", "tier": 1, "score": 100, "health": True, "fails": 0},
            "groq": {"type": "llm", "tier": 1, "score": 95, "health": True, "fails": 0},
            "cerebras": {"type": "llm", "tier": 1, "score": 90, "health": True, "fails": 0},
            "openrouter": {"type": "llm", "tier": 1, "score": 85, "health": True, "fails": 0},
            "pollinations": {"type": "image", "tier": 1, "score": 100, "health": True, "fails": 0},
            "ai_horde": {"type": "image", "tier": 1, "score": 90, "health": True, "fails": 0},
            "ollama": {"type": "llm", "tier": 3, "score": 100, "health": True, "fails": 0},
            "xtts": {"type": "tts", "tier": 2, "score": 100, "health": True, "fails": 0},
            "piper": {"type": "tts", "tier": 2, "score": 95, "health": True, "fails": 0},
            "whisper": {"type": "stt", "tier": 2, "score": 100, "health": True, "fails": 0},
            "flux": {"type": "image", "tier": 2, "score": 100, "health": True, "fails": 0},
            "sdxl": {"type": "image", "tier": 2, "score": 95, "health": True, "fails": 0},
            "comfyui": {"type": "image", "tier": 2, "score": 90, "health": True, "fails": 0},

            # Video providers
            "wan_video": {"type": "video", "tier": 1, "score": 100, "health": True, "fails": 0},
            "cogvideox": {"type": "video", "tier": 2, "score": 95, "health": True, "fails": 0},
            "stable_video_diffusion": {"type": "video", "tier": 2, "score": 90, "health": True, "fails": 0},
            "ltx_video": {"type": "video", "tier": 2, "score": 85, "health": True, "fails": 0},
            "pika": {"type": "video", "tier": 3, "score": 80, "health": True, "fails": 0},
            "pixabay": {"type": "video", "tier": 4, "score": 100, "health": True, "fails": 0},
            "pexels": {"type": "video", "tier": 4, "score": 95, "health": True, "fails": 0},
        }

    def get_providers_for_type(self, provider_type: str) -> List[str]:
        """Return a list of healthy providers for a given type, sorted by score and tier."""
        available = [name for name, info in self.providers.items()
                     if info["type"] == provider_type and info["health"]]
        # Sort by tier (lower is better), then score (higher is better)
        available.sort(key=lambda x: (self.providers[x]["tier"], -self.providers[x]["score"]))
        return available

    def mark_success(self, provider_name: str):
        if provider_name in self.providers:
            self.providers[provider_name]["fails"] = 0
            self.providers[provider_name]["score"] = min(100, self.providers[provider_name]["score"] + 5)
            self.providers[provider_name]["health"] = True

    def mark_failure(self, provider_name: str):
        if provider_name in self.providers:
            self.providers[provider_name]["fails"] += 1
            self.providers[provider_name]["score"] = max(0, self.providers[provider_name]["score"] - 15)
            if self.providers[provider_name]["fails"] >= 3:
                self.providers[provider_name]["health"] = False
                log.warning(f"Provider {provider_name} marked as UNHEALTHY.")

    async def execute_with_failover(self, provider_type: str, execution_func: Callable, *args, **kwargs) -> Any:
        """
        Executes the function using available providers, failing over automatically.
        The execution_func should take the provider_name as its first argument.
        """
        available_providers = self.get_providers_for_type(provider_type)
        if not available_providers:
            log.error(f"No healthy providers available for type: {provider_type}")
            raise Exception(f"Provider pool exhausted for type {provider_type}")

        for provider in available_providers:
            log.info(f"Attempting execution with provider: {provider}")
            try:
                # We expect the execution function to handle the actual routing based on the provider name
                result = await execution_func(provider, *args, **kwargs)
                if result:
                    self.mark_success(provider)
                    return result
            except Exception as e:
                log.warning(f"Provider {provider} failed: {e}")
                self.mark_failure(provider)
                # Continue to the next provider

        raise Exception(f"All available providers for {provider_type} failed.")

media_pool_manager = MediaPoolManager()
