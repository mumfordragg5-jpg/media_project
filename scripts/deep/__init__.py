"""Deep mode ("one video, one fact") pipeline for animal Shorts.

Modules:
    settings  – deep_config.toml + paths
    gemini    – text / vision / image / music calls (google-genai)
    tts       – pluggable TTS providers (edge default)
    script    – script + storyboard generation, fact check, titles, topic history
    footage   – Pixabay + Pexels search, Gemini frame scoring, Ken Burns fallback
    audio     – local SFX library, BGM beds, mixing and loudness normalisation
    captions  – 2-4 word caption chunks with keyword emphasis
    render    – FFmpeg shot normalisation + MoviePy caption compositing
    pipeline  – orchestration and QA report
"""
