import time
import random
from typing import Dict, Any, List
from utils.logger import get_logger

log = get_logger("MediaPoolManager")

class MediaPoolManager:
    """
    Enterprise Multi-Provider Media Pool.
    Handles queue routing, provider scoring, health checking, and automatic failover retries.
    Prioritizes free APIs, open-source local AI, and Ollama.
    """
    def __init__(self):
        # We store health scores (0-100) and fail counts for auto-failover
        self.providers = {
            "gemini": {"tier": 1, "score": 100, "fails": 0, "type": "remote"},
            "groq": {"tier": 1, "score": 100, "fails": 0, "type": "remote"},
            "cerebras": {"tier": 1, "score": 100, "fails": 0, "type": "remote"},
            "openrouter": {"tier": 1, "score": 100, "fails": 0, "type": "remote"},
            "pollinations": {"tier": 2, "score": 100, "fails": 0, "type": "remote"},
            "ai_horde": {"tier": 2, "score": 100, "fails": 0, "type": "remote"},
            "ollama": {"tier": 3, "score": 100, "fails": 0, "type": "local"}, # local fallback prioritized
            "xtts": {"tier": 3, "score": 100, "fails": 0, "type": "local"},
            "piper": {"tier": 3, "score": 100, "fails": 0, "type": "local"},
            "whisper": {"tier": 3, "score": 100, "fails": 0, "type": "local"},
            "flux": {"tier": 2, "score": 100, "fails": 0, "type": "remote"},
            "sdxl": {"tier": 2, "score": 100, "fails": 0, "type": "remote"},
            "comfyui": {"tier": 3, "score": 100, "fails": 0, "type": "local"}
        }

    def _sort_providers(self) -> List[str]:
        # Sort by: type (local > remote) -> tier (lowest first) -> score (highest first)
        return sorted(self.providers.keys(), key=lambda k: (
            0 if self.providers[k]["type"] == "local" else 1,
            self.providers[k]["tier"],
            -self.providers[k]["score"]
        ))

    def health_check(self):
        """Periodically heals providers over time"""
        for k in self.providers:
            if self.providers[k]["score"] < 100:
                self.providers[k]["score"] = min(100, self.providers[k]["score"] + 10)
                if self.providers[k]["score"] == 100:
                    self.providers[k]["fails"] = 0

    def route_request(self, task_type: str, fallback_chain: List[str] = None) -> str:
        """
        Routes a request to the best available provider in the pool.
        """
        self.health_check()
        candidates = fallback_chain if fallback_chain else self._sort_providers()

        for p in candidates:
            if p in self.providers and self.providers[p]["score"] > 50:
                log.info(f"Routing request '{task_type}' to provider '{p}'")
                return p

        # Absolute fallback if all else fails
        fallback = "ollama" if "ollama" in candidates else candidates[0]
        log.warning(f"All preferred providers unhealthy, falling back to {fallback}")
        return fallback

    def record_success(self, provider: str):
        if provider in self.providers:
            self.providers[provider]["fails"] = 0
            self.providers[provider]["score"] = min(100, self.providers[provider]["score"] + 5)

    def record_failure(self, provider: str):
        if provider in self.providers:
            self.providers[provider]["fails"] += 1
            self.providers[provider]["score"] = max(0, self.providers[provider]["score"] - 30)

media_pool = MediaPoolManager()
