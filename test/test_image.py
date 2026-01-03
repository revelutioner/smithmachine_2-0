from ultralytics import YOLO
import cv2

model = YOLO("model/best.pt")

img = cv2.imread("images/test.jpg")
results = model.predict(img, conf=0.25, verbose=False)

for r in results:
    if r.boxes is None:
        continue

    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        conf = float(box.conf[0])

        print(f"center=({cx:.1f}, {cy:.1f}), conf={conf:.3f}")

        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
        cv2.circle(img, (int(cx), int(cy)), 5, (0,0,255), -1)

cv2.imshow("result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()



