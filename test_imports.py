import sys

def test_imports():
    try:
        import agents.viral_intelligence_agent
        import agents.retention_agent
        import agents.thumbnail_intelligence_agent
        import agents.video_quality_agent
        import agents.humanizer_agent
        import agents.channel_memory_agent
        import agents.shorts_agent
        import agents.decision_agent
        import providers.media_pool
        import agents.algorithm_agent
        print("All enterprise module imports successful.")
        sys.exit(0)
    except Exception as e:
        print(f"Import failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_imports()
