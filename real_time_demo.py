import cv2
import random
import math
from models.trust_model import TrustModel
from fer import FER

# ------------------------------------------------
# HOW TO RUN:
#   pip install fer opencv-python
#   python real_time_demo.py
#   Press ESC to exit
# ------------------------------------------------

# --- Setup ---
trust_model = TrustModel()

# Dictionary to remember people across frames
# key = person ID like "H1", value = {"center": (x,y)}
tracked_people = {}
next_id = 1  # counter for assigning new IDs

# FER = Facial Expression Recognition library
# Detects 7 emotions: angry, disgust, fear, happy, sad, surprise, neutral
detector = FER()

# OpenCV face detector — pre-trained Haar Cascade model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Open default webcam (0 = first camera)
cap = cv2.VideoCapture(0)

print("Real-Time Trust System running. Press ESC to exit.")

# ------------------------------------------------
# Helper: Euclidean distance between two (x,y) points
# Used to match faces across frames — same person = nearby center
# ------------------------------------------------
def get_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

# ------------------------------------------------
# Main loop — runs once per camera frame (~30 times/second)
# ------------------------------------------------
while True:
    ret, frame = cap.read()  # read one frame from webcam
    if not ret:
        break  # camera disconnected or failed

    # Convert to grayscale — face detector works on grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect all faces in this frame
    # Returns list of (x, y, width, height) rectangles
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    new_tracked = {}  # will replace tracked_people at end of frame

    for (x, y, w, h) in faces:
        # Calculate the center point of this face rectangle
        center = (x + w // 2, y + h // 2)

        # --- Identity Matching ---
        # Check if this face matches anyone we were tracking last frame
        # We do this by finding a previously tracked person whose center
        # is within 80 pixels of this face's center
        assigned_id = None

        for pid, data in tracked_people.items():
            old_center = data["center"]
            if get_distance(center, old_center) < 80:
                assigned_id = pid
                break

        # If no match found — this is a new person
        if assigned_id is None:
            assigned_id = f"H{next_id}"
            next_id += 1
            trust_model.initialize(assigned_id)  # start at neutral 0.5

        # --- Emotion Detection ---
        # Crop just the face region from the frame
        face_img = frame[y:y + h, x:x + w]

        emotion_label = "neutral"
        emotion_score = 0.5  # default if detection fails

        try:
            # FER analyses the face image and returns probabilities
            # e.g. {"happy": 0.87, "neutral": 0.08, "angry": 0.02, ...}
            result = detector.detect_emotions(face_img)

            if result:
                emotions = result[0]["emotions"]
                # Pick the emotion with the highest probability
                emotion_label = max(emotions, key=emotions.get)
                emotion_score = emotions[emotion_label]

        except:
            pass  # if detection fails, keep defaults

        # --- Trust Update ---
        # In real-time mode, success is still simulated randomly
        # because we don't have a task completion signal from the environment
        # This is a known limitation — in future work, real task outcomes
        # would come from robot sensor feedback
        success = random.choice([True, False])

        trust_model.update(assigned_id, success, emotion_score)
        trust_value = trust_model.get_trust(assigned_id)

        # Remember this person for next frame
        new_tracked[assigned_id] = {"center": center}

        # --- Draw on Frame ---
        # Green rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Label above face: ID, emotion, trust score
        text = f"{assigned_id}: {emotion_label} | Trust={trust_value:.2f}"
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Update tracking memory with this frame's detections
    tracked_people = new_tracked

    # Show the annotated frame
    cv2.imshow("TRUST-HRI: Real-Time Trust System", frame)

    # Exit when ESC key (code 27) is pressed
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
