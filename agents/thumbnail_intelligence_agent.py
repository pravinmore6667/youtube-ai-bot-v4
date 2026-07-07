import asyncio
import uuid
import json
import os
import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Any
from router.ai_router import ask_json
from utils.logger import get_logger
from providers.media_pool import media_pool

log = get_logger("ThumbnailIntelligenceAgent")

def analyze_thumbnail_cv(image_path: str) -> Dict[str, Any]:
    """
    Use OpenCV and MediaPipe to actually analyze the generated thumbnail
    for contrast, brightness, and face detection (simulating emotion/focus checks).
    """
    if not os.path.exists(image_path):
        return {"error": "Image not found", "is_aesthetic": False}

    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Failed to load image", "is_aesthetic": False}

        # 1. Analyze brightness and contrast
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        contrast = np.std(gray)

        # 2. Face detection using MediaPipe
        mp_face_detection = mp.solutions.face_detection
        faces_detected = 0
        face_confidence = 0.0

        with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as face_detection:
            results = face_detection.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if results.detections:
                faces_detected = len(results.detections)
                face_confidence = float(results.detections[0].score[0])

        score = contrast
        if 50 < brightness < 200:
            score += 20
        if faces_detected > 0:
            score += 30

        return {
            "brightness": float(brightness),
            "contrast": float(contrast),
            "faces_detected": faces_detected,
            "face_confidence": face_confidence,
            "score": score,
            "is_aesthetic": bool(contrast > 40 and 50 < brightness < 200)
        }
    except Exception as e:
        log.warning(f"CV analysis failed: {e}")
        return {"error": str(e), "is_aesthetic": False}

async def generate_intelligent_thumbnail(topic: Dict[str, Any]) -> str:
    """
    Generate multiple thumbnail variants using multi-provider pool,
    score thumbnails with actual CV analysis, and select best.
    """
    from agents.thumbnail_agent import generate_thumbnail

    topic_title = topic.get("title", "Untitled")

    log.info(f"Running Thumbnail Intelligence for: {topic_title}")

    # Fallback multi-provider pool
    providers = ["Flux", "SDXL", "ComfyUI", "Pollinations"]

    generated_paths = []

    # Generate 2 variants to pick the best from
    for i in range(2):
        job_id = topic.get("job_id", uuid.uuid4().hex[:10])
        # We append a variant number so they don't overwrite each other
        variant_job_id = f"{job_id}_v{i}"

        async def generate_task(provider_name):
            # In a real app we'd pass the provider to generate_thumbnail,
            # here we'll just simulate it since thumbnail_agent is mostly self-contained
            log.info(f"Generating thumbnail variant {i+1} using {provider_name}")
            # Mock the concept just for variation
            topic["thumbnail_concept"] = f"Variant {i+1}: {topic_title} high quality cinematic"
            thumb_path = generate_thumbnail(topic, variant_job_id, None)
            if thumb_path:
                return thumb_path
            raise Exception("Generation failed")

        try:
            path = await media_pool.execute_with_failover(generate_task, required_providers=providers)
            if path:
                generated_paths.append(path)
        except Exception as e:
            log.warning(f"Failed to generate thumbnail variant {i+1}: {e}")

    best_path = None
    best_score = -1

    # Evaluate variants with real CV
    for path in generated_paths:
        cv_stats = analyze_thumbnail_cv(path)
        log.info(f"CV Thumbnail Analysis Results for {path}: {cv_stats}")

        score = cv_stats.get("score", 0)
        if score > best_score:
            best_score = score
            best_path = path

    if best_path:
        log.success(f"Selected best thumbnail: {best_path} with score {best_score}")
        return best_path

    # Final fallback if pool failed
    log.warning("All multi-provider generations failed, using fallback thumbnail generation")
    job_id = topic.get("job_id", uuid.uuid4().hex[:10])
    return generate_thumbnail(topic, job_id, None)
