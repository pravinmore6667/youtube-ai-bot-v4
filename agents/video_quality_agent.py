import asyncio
import cv2
import os
import numpy as np
from router.ai_router import ask
from utils.logger import get_logger

log = get_logger("VideoQualityAgent")

def analyze_clip_cv(clip_path: str) -> dict:
    """
    Use OpenCV to analyze the actual video clip for motion, brightness,
    and contrast to determine its cinematic quality score without relying purely on LLMs.
    """
    if not os.path.exists(clip_path):
        return {"error": "Clip not found"}

    try:
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            return {"error": "Could not open video"}

        frame_count = 0
        total_brightness = 0
        total_contrast = 0
        total_motion = 0

        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            return {"error": "Could not read first frame"}

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count > 60: # Limit analysis to max 60 frames for speed
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Analyze brightness & contrast
            total_brightness += np.mean(gray)
            total_contrast += np.std(gray)

            # Analyze motion using frame differencing
            diff = cv2.absdiff(prev_gray, gray)
            total_motion += np.mean(diff)

            prev_gray = gray

        cap.release()

        if frame_count == 0:
            return {"error": "No frames analyzed"}

        avg_brightness = total_brightness / frame_count
        avg_contrast = total_contrast / frame_count
        avg_motion = total_motion / frame_count

        # Calculate a basic aesthetic score (0-100) based on contrast and motion
        # Good contrast (not too washed out) and some motion (not completely static)
        contrast_score = min(100, max(0, avg_contrast * 2)) # 50 std dev = 100
        motion_score = min(100, max(0, avg_motion * 10)) # 10 mean diff = 100
        brightness_score = 100 - abs(128 - avg_brightness) / 128 * 100 # Closer to 128 is better

        overall_score = int((contrast_score * 0.4) + (brightness_score * 0.3) + (motion_score * 0.3))

        return {
            "brightness": float(avg_brightness),
            "contrast": float(avg_contrast),
            "motion": float(avg_motion),
            "cinematic_score": overall_score
        }
    except Exception as e:
        log.warning(f"CV Clip analysis failed: {e}")
        return {"error": str(e)}

async def generate_and_select_best_clip(prompt: str, dest: str) -> str | None:
    """
    Generate multiple AI clips (simulated tournament), compare visual quality,
    score cinematic quality, score relevance to script, reject low-quality clips,
    and select best scene automatically using the enterprise media pool.
    """
    from agents.video_agent import _get_clip_for_query
    from providers.media_pool import media_pool

    log.info(f"Initiating multi-clip tournament for prompt: '{prompt[:50]}'")

    # Try up to 3 providers in fallback sequence to generate/select the best clip
    fallback_chain = ["wan_video", "cogvideox", "stable_video_diffusion", "ltx_video", "pika", "pixabay", "pexels"]

    best_clip_path = None
    highest_score = -1

    for attempt in range(3):
        provider = media_pool.route_request("video", fallback_chain=fallback_chain)
        log.info(f"Attempting video generation with provider: {provider}")

        # In a real system, _get_clip_for_query would be mapped to the specific provider API
        clip_path = _get_clip_for_query(f"{prompt} ({provider})", dest)

        if clip_path:
            # 1. Use real Computer Vision to score the clip
            cv_stats = analyze_clip_cv(clip_path)
            log.info(f"CV Clip Analysis Results for {provider}: {cv_stats}")

            cv_score = cv_stats.get("cinematic_score", 50)

            # 2. Use AI to score scene relevance based on prompt context
            eval_prompt = f"""
You are a Cinematic Quality Engine.
We have retrieved a video clip for the prompt: "{prompt}".
The clip's physical CV analysis shows a motion and contrast score of {cv_score}/100.
Score its overall relevance and thematic fit on a scale of 0-100.
Return ONLY the final average score as an integer (e.g., 85).
"""
            try:
                ai_score_str = await ask(eval_prompt, is_fast=True)
                ai_score = int(ai_score_str.strip())
                final_score = int((cv_score + ai_score) / 2)
            except Exception:
                final_score = cv_score
                ai_score = "N/A"

            log.success(f"Candidate clip {clip_path} scored: {final_score}/100 (CV: {cv_score}, AI: {ai_score}) via {provider}")

            if final_score > highest_score:
                highest_score = final_score
                best_clip_path = clip_path

            # If we find a highly cinematic clip early, reject low-quality ones and break
            if final_score >= 80:
                media_pool.record_success(provider)
                break
            elif final_score < 40:
                log.warning(f"Clip from {provider} rejected due to low quality ({final_score}/100).")
                media_pool.record_failure(provider)
        else:
            media_pool.record_failure(provider)

    if best_clip_path:
        log.success(f"Tournament concluded. Selected BEST clip: {best_clip_path} with score: {highest_score}/100")
        return best_clip_path

    log.warning(f"Tournament failed to yield any valid clips for prompt: '{prompt[:50]}'")
    return None
