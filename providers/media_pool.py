import asyncio
import time
from typing import Dict, Any, Callable, List
from utils.logger import get_logger

log = get_logger("MediaPool")

class MediaPoolManager:
    """
    Enterprise Multi-Provider Media Pool.
    Manages queue, retries, health checking, scoring, and auto failover
    for free APIs, open-source local AI, and Ollama.
    """
    def __init__(self):
        self.providers = []
        self.health_status = {}
        self._init_providers()
        self.retry_queue = asyncio.Queue()

    def _init_providers(self):
        # Priority 1: Free APIs, Priority 2: Open-source local AI, Priority 3: Local Ollama fallback
        self.providers = [
            {"name": "gemini", "priority": 1, "type": "text"},
            {"name": "groq", "priority": 1, "type": "text"},
            {"name": "cerebras", "priority": 1, "type": "text"},
            {"name": "openrouter", "priority": 1, "type": "text"},
            {"name": "pollinations", "priority": 1, "type": "image"},
            {"name": "ai_horde", "priority": 2, "type": "image"},
            {"name": "xtts", "priority": 2, "type": "audio"},
            {"name": "piper", "priority": 2, "type": "audio"},
            {"name": "whisper", "priority": 2, "type": "audio"},
            {"name": "flux", "priority": 2, "type": "image"},
            {"name": "sdxl", "priority": 2, "type": "image"},
            {"name": "comfyui", "priority": 2, "type": "image"},
            {"name": "ollama", "priority": 3, "type": "text"}
        ]
        for p in self.providers:
            self.health_status[p["name"]] = {"healthy": True, "score": 100, "failures": 0}

    def _health_checker(self, provider_name: str, success: bool):
        """Update health and provider score based on success/failure."""
        status = self.health_status[provider_name]
        if success:
            status["score"] = min(100, status["score"] + 5)
            status["failures"] = 0
            status["healthy"] = True
        else:
            status["score"] = max(0, status["score"] - 20)
            status["failures"] += 1
            if status["failures"] >= 3:
                status["healthy"] = False
                log.warning(f"Provider {provider_name} marked as unhealthy.")

    def score_provider(self, provider: Dict[str, Any]) -> int:
        """Score based on priority and health."""
        base_score = self.health_status[provider["name"]]["score"]
        # Priority 1 is best (highest weight)
        priority_weight = (4 - provider["priority"]) * 20
        return base_score + priority_weight

    def get_best_provider(self, task_type: str) -> Dict[str, Any]:
        """Get best healthy provider for a given task type."""
        candidates = [p for p in self.providers if p["type"] == task_type and self.health_status[p["name"]]["healthy"]]
        if not candidates:
            log.warning(f"No healthy providers available for {task_type}. Attempting to use unhealthy fallbacks.")
            candidates = [p for p in self.providers if p["type"] == task_type]

        if not candidates:
            raise RuntimeError(f"No providers configured for task type: {task_type}")

        # Sort by score descending
        candidates.sort(key=self.score_provider, reverse=True)
        return candidates[0]

    async def failover(self, task_type: str, exclude_providers: List[str]) -> Dict[str, Any]:
        """Find next best provider excluding failed ones."""
        candidates = [p for p in self.providers if p["type"] == task_type and p["name"] not in exclude_providers]
        if not candidates:
            raise RuntimeError(f"All providers failed for task type: {task_type}")
        candidates.sort(key=self.score_provider, reverse=True)
        return candidates[0]

    async def execute_with_retry(self, task_type: str, execute_fn: Callable, max_retries: int = 3) -> Any:
        """Execute a task with queue management, automatic retries, and failover routing."""
        failed_providers = []
        attempt = 0

        while attempt < max_retries:
            try:
                provider = await self.failover(task_type, failed_providers) if failed_providers else self.get_best_provider(task_type)
            except RuntimeError as e:
                log.error(str(e))
                break

            log.info(f"Executing task with {provider['name']} (Attempt {attempt + 1})")
            try:
                # Add to queue logic (simplified for execution)
                await self.retry_queue.put({"provider": provider["name"], "attempt": attempt})

                # Dequeue and execute
                task_info = await self.retry_queue.get()
                result = await execute_fn(provider["name"])

                self._health_checker(provider["name"], True)
                self.retry_queue.task_done()
                return result
            except Exception as e:
                log.error(f"Execution failed with {provider['name']}: {e}")
                self._health_checker(provider["name"], False)
                failed_providers.append(provider["name"])
                attempt += 1
                await asyncio.sleep(1) # Backoff

        raise RuntimeError(f"Failed to execute task {task_type} after {max_retries} retries across pool.")

media_pool = MediaPoolManager()
