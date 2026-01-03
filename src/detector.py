from ultralytics import YOLO
import numpy as np


class Detector:
    def __init__(self, model_path, conf_th=0.40):
        """
        model_path : best.pt のパス
        conf_th    : 信頼度閾値
        """
        self.model = YOLO(model_path)
        self.conf_th = conf_th

    def detect(self, frame):
        """
        frame : numpy.ndarray (BGR)
        return:
          None または
          {
            "bbox": (x1, y1, x2, y2),
            "center": (cx, cy),
            "conf": conf
          }
        """
        results = self.model.predict(
            frame,
            conf=self.conf_th,
            verbose=False
        )[0]

        if results.boxes is None or len(results.boxes) == 0:
            return None

        # 最も信頼度が高い検出を使う
        idx = int(results.boxes.conf.argmax())
        box = results.boxes.xyxy[idx].cpu().numpy()
        conf = float(results.boxes.conf[idx])

        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        return {
            "bbox": (int(x1), int(y1), int(x2), int(y2)),
            "center": (int(cx), int(cy)),
            "conf": conf
        }
