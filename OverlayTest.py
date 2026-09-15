import cv2
import numpy as np

# --- Step 1: Fake a "webcam frame" ---
# A plain blue-gray background, standing in for your camera feed
bg = np.full((480, 640, 3), (180, 140, 100), dtype=np.uint8)  # BGR color
cv2.putText(bg, "This is the 'camera feed'", (120, 240),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

# --- Step 2: Fake a "mask.png" with transparency ---
# A red circle with a soft, fading edge, on a transparent canvas
size = 200
fg = np.zeros((size, size, 4), dtype=np.uint8)  # 4 channels: B, G, R, Alpha
center = size // 2
for y in range(size):
    for x in range(size):
        dist = np.sqrt((x - center) ** 2 + (y - center) ** 2)
        if dist < center:
            fg[y, x] = (0, 0, 255, 255)          # solid red, fully opaque
        elif dist < center + 10:
            fade = max(0, 255 - int((dist - center) / 15 * 255))
            fg[y, x] = (0, 0, 255, fade)          # fading edge
        # else stays (0,0,0,0) — fully transparent

# --- Step 3: The overlay function (same one from before) ---
def overlay(bg, fg, x, y, w, h):
    fg = cv2.resize(fg, (w, h))
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, bg.shape[1]), min(y + h, bg.shape[0])
    fg = fg[y1 - y:y2 - y, x1 - x:x2 - x]
    alpha = fg[:, :, 3:] / 255.0
    bg[y1:y2, x1:x2] = fg[:, :, :3] * alpha + bg[y1:y2, x1:x2] * (1 - alpha)

# --- Step 4: Stamp it where a "face" would be ---
overlay(bg, fg, x=220, y=140, w=200, h=200)

cv2.imshow("overlay demo", bg)
cv2.waitKey(0)
cv2.destroyAllWindows()