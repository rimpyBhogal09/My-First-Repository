import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ok, frame = cap.read()
    if not ok:
        print("Failed to read frame")
        break
    cv2.imshow("test", cv2.flip(frame, 1))
    if cv2.waitKey(1) & 0xFF == 27:   # Esc to quit
        break

cap.release()
cv2.destroyAllWindows()