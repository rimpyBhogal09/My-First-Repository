import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Set up the face detector
options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path="blaze_face_short_range.tflite"),
        running_mode=vision.RunningMode.VIDEO
)
detector = vision.FaceDetector.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
timestamp = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    timestamp += 33  # roughly one frame at 30fps, in milliseconds

    # MediaPipe wants RGB, OpenCV gives us BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect_for_video(mp_image, timestamp)

    for detection in result.detections:
        box = detection.bounding_box
        x, y, w, h = box.origin_x, box.origin_y, box.width, box.height
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        print(f"Face at x={x}, y={y}, w={w}, h={h}")

    cv2.imshow("face detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()