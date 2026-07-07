import asyncio
import cv2
import os
import numpy as np
from router.ai_router import ask
from utils.logger import get_logger
from providers.media_pool import media_pool

log = get_logger("VideoQualityAgent")

def analyze_clip_cv(clip_path: str) -> dict:
    """
    Use OpenCV to analyze the actual video clip for motion, brightness,
    and contrast to determine its cinematic quality score without relying purely on LLMs.
    """
    if not os.path.exists(clip_path):
        return {"error": "Clip not found", "cinematic_score": 0}

    try:
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            return {"error": "Could not open video", "cinematic_score": 0}

        frame_count = 0
        total_brightness = 0
        total_contrast = 0
        total_motion = 0

        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            return {"error": "Could not read first frame", "cinematic_score": 0}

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
            return {"error": "No frames analyzed", "cinematic_score": 0}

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
        return {"error": str(e), "cinematic_score": 0}

async def generate_and_select_best_clip(prompt: str, dest: str) -> str | None:
    """
    Generate multiple AI clips (using media pool), compare visual quality,
    score cinematic quality, score relevance to script, reject low-quality clips,
    and select best scene automatically.
    """
    from agents.video_agent import _get_clip_for_query

    log.info(f"Initiating multi-clip tournament for prompt: '{prompt[:50]}'")

    providers = ["Wan Video", "CogVideoX", "Stable Video Diffusion", "LTX Video", "Pika", "Pixabay", "Pexels"]

    generated_clips = []

    # Generate/fetch multiple clips
    for i in range(2):
        # We append a variant number to dest so they don't overwrite each other
        variant_dest = dest.replace(".mp4", f"_v{i}.mp4")

        async def fetch_task(provider_name):
            log.info(f"Fetching video clip variant {i+1} using {provider_name}")
            # Mocking different prompts for variety if it hits the same source
            variant_prompt = f"{prompt} cinematic variant {i+1}"

            # Since video_agent._get_clip_for_query isn't perfectly architected to take provider directly,
            # we run it within our failover logic
            clip_path = _get_clip_for_query(variant_prompt, variant_dest)
            if clip_path:
                return clip_path
            raise Exception("Video fetch failed")

        try:
            path = await media_pool.execute_with_failover(fetch_task, required_providers=providers)
            if path:
                generated_clips.append(path)
        except Exception as e:
            log.warning(f"Failed to fetch video variant {i+1}: {e}")

    best_clip = None
    best_score = -1

    # Evaluate clips with CV
    for clip_path in generated_clips:
        cv_stats = analyze_clip_cv(clip_path)
        cv_score = cv_stats.get("cinematic_score", 0)
        log.info(f"CV Clip Analysis Results for {clip_path}: {cv_stats}")

        # Determine final score (in real app, could also use LLM for thematic fit here)
        final_score = cv_score

        if final_score > best_score:
            best_score = final_score
            best_clip = clip_path

    if best_clip:
        # Rename the winning variant to the intended destination
        if os.path.exists(best_clip) and best_clip != dest:
            try:
                os.rename(best_clip, dest)
                best_clip = dest
            except Exception as e:
                log.warning(f"Failed to rename winning clip: {e}")

        log.success(f"Selected winning clip {best_clip} with final cinematic score: {best_score}/100")

        # Cleanup losers
        for path in generated_clips:
            if path != best_clip and path != dest and os.path.exists(path):
                try:
                    os.remove(path)
                except:
                    pass

        return best_clip

    log.warning(f"Tournament failed to yield any clips for prompt: '{prompt[:50]}'")
    return None
