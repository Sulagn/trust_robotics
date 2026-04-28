import mediapipe as mp

# Initialize MediaPipe Pose solution
mp_pose = mp.solutions.pose

def detect_pose(frame):
    # MediaPipe Pose detects 33 body landmarks from a camera frame
    # Examples: shoulders, elbows, wrists, hips, knees
    # This gives the robot information about body posture and gestures
    with mp_pose.Pose() as pose:
        results = pose.process(frame)
        # Returns landmark object — or None if no person detected
        return results.pose_landmarks
