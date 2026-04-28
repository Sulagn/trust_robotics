import cv2

def detect_humans(frame):
    # Convert colour frame to grayscale — face detector works on grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Load OpenCV's pre-trained Haar Cascade face detector
    # This file ships with OpenCV — no download needed
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    # detectMultiScale scans image at multiple zoom levels
    # scaleFactor=1.3: how much image is reduced each scan pass
    # minNeighbors=5: how many detections needed to confirm a face
    # Returns list of (x, y, width, height) for each face found
    faces = detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    return faces
