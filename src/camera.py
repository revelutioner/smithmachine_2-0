import cv2


class Camera:
    def __init__(self, camera_id=0, width=640, height=480):
        """
        camera_id : 使用するカメラ番号（通常は0）
        width     : フレーム幅
        height    : フレーム高さ
        """
        self.cap = cv2.VideoCapture(camera_id)

        if not self.cap.isOpened():
            raise RuntimeError("カメラを開けませんでした")

        # 解像度設定（カメラが対応していない場合は無視される）
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None

    # 左右反転を解除
        frame = cv2.flip(frame, 1)

        return frame

    def release(self):
        """
        カメラ解放
        """
        if self.cap is not None:
            self.cap.release()

