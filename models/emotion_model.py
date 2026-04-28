import random

def get_emotion_score():
    # Each emotion has a score range reflecting its valence:
    # happy  → high range (0.7–1.0) → positive nudge to trust
    # neutral → middle range (0.4–0.6) → near-zero nudge
    # angry  → low range (0.0–0.3) → negative nudge to trust
    emotions = {
        "happy":   random.uniform(0.7, 1.0),
        "neutral": random.uniform(0.4, 0.6),
        "angry":   random.uniform(0.0, 0.3)
    }

    # Randomly pick one emotion label
    emotion = random.choice(list(emotions.keys()))

    # Return both the label (for display) and the score (for trust calculation)
    return emotion, emotions[emotion]
