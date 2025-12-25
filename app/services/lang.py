from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

def detect_lang(text: str) -> str:
    """
    Returns: 'ru', 'en' (fallback to 'en')
    """
    if not text or len(text.strip()) < 3:
        return "en"

    try:
        lang = detect(text)
    except Exception:
        return "en"

    # langdetect may return 'uk', 'kk', etc. We map only what we support.
    if lang.startswith("ru"):
        return "ru"
    if lang.startswith("en"):
        return "en"
    # If unknown, choose English as safe fallback
    return "en"
