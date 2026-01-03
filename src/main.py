import sys
import time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from typing import Optional
from src.camera import Camera
from src.detector import Detector
from src.sound import SoundPlayer


# ===== UI helper =====
def draw_multiline_text(frame, lines, x=20, y=40, line_h=34,
                        scale=0.9, thickness=2, color=(255, 255, 255)):
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x, y + i * line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA
        )


def input_goal_on_screen(window_name: str, camera: Camera) -> Optional[int]:
    """
    画面上で目標回数を入力（数字キー）。Enter確定、Backspaceで削除、q/ESCで終了。
    """
    typed = ""

    while True:
        frame = camera.get_frame()
        if frame is None:
            # カメラが取れない場合は黒背景
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 暗幕オーバーレイ
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.35, overlay, 0.65, 0)

        lines = [
            "Target Reps Input(only number)",
            f"TARGET = {typed if typed else '_'}",
            "ENT:confirm/BS:delete q/ESC: quit",
        ]
        draw_multiline_text(frame, lines, x=20, y=50)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):  # ESC or q
            return None
        if key in (8, 127):  # Backspace (platform dependent)
            typed = typed[:-1]
            continue
        if key in (10, 13):  # Enter
            if typed.isdigit() and int(typed) > 0:
                return int(typed)
            else:
                # 無効入力時は軽く警告表示（次フレームで）
                typed = ""
                continue
        if ord("0") <= key <= ord("9"):
            # 桁数暴走防止（最大3桁くらい）
            if len(typed) < 3:
                typed += chr(key)


def main():
    camera = Camera()
    detector = Detector("model/best2.pt")

    # ===== 追加サウンド =====
    sound_good = SoundPlayer("assets/good.wav")
    sound_great = SoundPlayer("assets/great.wav")
    sound_goal = SoundPlayer("assets/kansei.mp3")  # 目標達成

    # 既存（必要なら残す）
    sound_ng = SoundPlayer("assets/batu.mp3")
    sound_success = SoundPlayer("assets/ouen.mp3")  # 下に戻った時の歓声（好みで）

    window_name = "Barbell Detection"
    cv2.namedWindow(window_name)

    # ===== 目標回数を画面で入力 =====
    goal = input_goal_on_screen(window_name, camera)
    if goal is None:
        camera.release()
        cv2.destroyAllWindows()
        return

    # ===== 状態変数 =====
    frame_count = 0
    last_cx = None
    last_cy = None

    upper_count = 0
    lower_count = 0
    barbell_up = False

    rep_count = 0
    goal_reached = False

    # NG音の連打防止
    last_ng_time = 0.0
    ng_cooldown_sec = 0.8

    # 表示用
    y_upper_line = 200
    y_lower_line = 250
    x_min = 150
    x_max = 450

    while True:
        frame = camera.get_frame()
        if frame is None:
            break

        frame_count += 1

        # ===== 判定ライン描画 =====
        cv2.line(frame, (0, y_upper_line), (frame.shape[1], y_upper_line), (0, 255, 255), 2)
        cv2.line(frame, (0, y_lower_line), (frame.shape[1], y_lower_line), (0, 255, 255), 2)

        # ===== x制限ライン描画 =====
        cv2.line(frame, (x_min, 0), (x_min, frame.shape[0]), (0, 0, 255), 2)
        cv2.line(frame, (x_max, 0), (x_max, frame.shape[0]), (0, 0, 255), 2)

        # ===== YOLOは2フレームに1回 =====
        result = None
        if frame_count % 2 == 0:
            result = detector.detect(frame)

        if result is not None:
            cx, cy = result["center"]
            last_cx = cx
            last_cy = cy

            x1, y1, x2, y2 = result["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
        else:
            cx = last_cx
            cy = last_cy

        # ===== 判定ロジック =====
        if cx is not None and cy is not None:

            # ---- x範囲チェック（最優先）----
            if cx < x_min or cx > x_max:
                now = time.monotonic()
                if now - last_ng_time >= ng_cooldown_sec:
                    sound_ng.play()
                    last_ng_time = now

                # y判定を止める（重要）
                upper_count = 0
                lower_count = 0
                barbell_up = False

            else:
                # ---- 上判定（y < 200）----
                if cy < y_upper_line:
                    upper_count += 1
                else:
                    upper_count = 0

                # ---- 下判定（y >= 250）----
                if cy >= y_lower_line:
                    lower_count += 1
                else:
                    lower_count = 0

                # ===== 上に到達（2連続）→ ここで回数カウント＆サウンド =====
                if upper_count >= 2 and not barbell_up:
                    barbell_up = True
                    upper_count = 0

                    if not goal_reached:
                        rep_count += 1

                        # 目標到達サウンド（最優先、1回だけ）
                        if rep_count >= goal:
                            sound_goal.play()
                            goal_reached = True
                            print(f"[GOAL] {rep_count}/{goal} reached!")
                        else:
                            # 半分以下 → good、半分超え〜目標未満 → great
                            if rep_count <= (goal // 2):
                                sound_good.play()
                                print(f"[GOOD] {rep_count}/{goal}")
                            else:
                                sound_great.play()
                                print(f"[GREAT] {rep_count}/{goal}")

                # 下に戻った（2連続） → 次のレップを許可
                if barbell_up and lower_count >= 2:
                    barbell_up = False
                    lower_count = 0

                    # ここで追加の効果音を鳴らしたいなら（ゴール達成後は邪魔なので鳴らさない）
                    if not goal_reached:
                        sound_success.play()

            # ===== 状態表示 =====
            # 進捗バー
            bar_w = 320
            bar_h = 18
            bx, by = 20, 90
            cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (255, 255, 255), 2)

            progress = 0 if goal <= 0 else int(bar_w * min(rep_count, goal) / goal)
            cv2.rectangle(frame, (bx, by), (bx + progress, by + bar_h), (255, 255, 255), -1)

            # テキスト
            cv2.putText(frame, f"TARGET: {goal}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"COUNT : {rep_count}/{goal}", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.putText(frame, f"x={cx} y={cy} up={barbell_up}", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            if goal_reached:
                cv2.putText(frame, "GOAL REACHED!", (20, 175),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
                
        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
