import cv2
import random
import math
from models.trust_model import TrustModel
from robot_controller import RobotController
from fer import FER

# ------------------------------------------------
# HOW TO RUN:
#   pip install fer opencv-python
#   python real_time_tracking_demo.py
#   Press ESC to exit
#
# DIFFERENCE FROM real_time_demo.py:
#   This version adds proper identity persistence —
#   people who temporarily leave the frame keep their
#   trust score when they return (up to MAX_MISSED frames)
#   It also shows the robot's action decision on screen.
# ------------------------------------------------

# --- Setup ---
trust_model = TrustModel()
robot = RobotController()

# Tracking memory: {person_id: {"center": (x,y), "missed": int}}
# "missed" counts how many consecutive frames someone was not detected
tracked_people = {}
next_id = 1

# How many frames a person can disappear before we forget them
# At 30fps, 10 frames = ~0.33 seconds of tolerance
MAX_MISSED = 10

# How close two face centers must be to count as the same person (pixels)
DIST_THRESHOLD = 120

# Emotion and face detectors
detector = FER()
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

print("TRUST-HRI: Identity Tracking Demo running. Press ESC to exit.")

# ------------------------------------------------
# Main loop
# ------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Dictionaries to pass to robot decision this frame
    positions = {}      # {person_id: (x,y) center}
    emotion_scores = {} # {person_id: float 0-1}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # --- Increment missed counter for everyone ---
    # If they get detected this frame, their counter resets to 0
    for pid in tracked_people:
        tracked_people[pid]["missed"] += 1

    # --- Process each detected face ---
    for (x, y, w, h) in faces:
        center = (x + w // 2, y + h // 2)

        # Find closest existing tracked person within threshold
        assigned_id = None
        min_dist = float("inf")

        for pid, data in tracked_people.items():
            dist = distance(center, data["center"])
            if dist < DIST_THRESHOLD and dist < min_dist:
                min_dist = dist
                assigned_id = pid

        # No match found — register as new person
        if assigned_id is None:
            assigned_id = f"H{next_id}"
            next_id += 1
            trust_model.initialize(assigned_id)
            tracked_people[assigned_id] = {
                "center": center,
                "missed": 0
            }
        else:
            # Update existing person's position and reset missed counter
            tracked_people[assigned_id]["center"] = center
            tracked_people[assigned_id]["missed"] = 0

        # --- Emotion Detection ---
        face_img = frame[y:y + h, x:x + w]
        emotion_label = "neutral"
        emotion_score = 0.5

        try:
            result = detector.detect_emotions(face_img)
            if result:
                emotions = result[0]["emotions"]
                emotion_label = max(emotions, key=emotions.get)
                emotion_score = emotions[emotion_label]
        except:
            pass

        # --- Trust Update ---
        success = random.choice([True, False])
        trust_model.update(assigned_id, success, emotion_score)
        trust_value = trust_model.get_trust(assigned_id)

        # Store for robot decision
        positions[assigned_id] = center
        emotion_scores[assigned_id] = emotion_score

        # --- Draw face box and trust label ---
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        text = f"{assigned_id}: {emotion_label} | Trust={trust_value:.2f}"
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # --- Remove people who have been missing too long ---
    to_delete = [pid for pid, data in tracked_people.items()
                 if data["missed"] > MAX_MISSED]
    for pid in to_delete:
        del tracked_people[pid]

    # --- Robot Decision ---
    # Only make a decision if at least one person is being tracked
    if trust_model.trust:
        action, target, scores = robot.decide_action(
            trust_model.trust,
            positions,
            emotion_scores
        )

        # Display robot action at top of screen
        cv2.putText(frame, f"Robot: {action} -> {target}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Display score for each tracked person below the action
        y_offset = 80
        for h, s in scores.items():
            cv2.putText(frame, f"{h} combined score: {s:.2f}",
                        (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y_offset += 30

        robot.execute(action, target)

    cv2.imshow("TRUST-HRI: Identity Tracking System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
