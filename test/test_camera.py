import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
from src.camera import Camera

camera = Camera()

window_name = "camera test"
cv2.namedWindow(window_name)

while True:
    frame = camera.get_frame()
    if frame is None:
        break

    cv2.imshow(window_name, frame)

    # qキーで終了
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # ×ボタンで終了
    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

camera.release()
cv2.destroyAllWindows()
