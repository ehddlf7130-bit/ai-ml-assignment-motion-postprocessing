# 보너스 시각화: 원본 영상 / Unity 캐릭터(제공된 보정) / Unity 캐릭터(제공 + 추가 보정)를 나란히 붙인다.
# Unity 캡처는 unity/MotionCapture.cs 로 만든 프레임 PNG 폴더 두 개를 쓴다 (README 참고).
# 사용법 (final_project 폴더에서):
#   python scripts/p1_6_unity_compare.py <제공된 보정 PNG 폴더> <제공+추가 PNG 폴더> [이름] [영상 경로]
# 결과: data/figures/<이름>/unity_compare.mp4, unity_compare_stills.png
import os
import sys

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_PROVIDED, DIR_EXTRA = sys.argv[1], sys.argv[2]
NAME = sys.argv[3] if len(sys.argv) > 3 else "osa_shoot_0211_0226"
VIDEO = sys.argv[4] if len(sys.argv) > 4 else os.path.join(ROOT, "data", "raw_videos", "Shoot", f"{NAME}.mp4")
OUT = os.path.join(ROOT, "data", "figures", NAME)
STILLS = [291, 296, 299]  # 오류 직전(기준), 멈춘 자세에서 다리 오류, 좌우 뒤바뀜
UNITY_CROP = (213, 200, 1067, 680)  # 1280x720 캡처에서 캐릭터 주변만 16:9로 확대 (x0, y0, x1, y1)
W, H, BAR = 640, 360, 56  # 높이 416: 동영상 코덱이 요구하는 16의 배수
LABELS = ["Video", "Unity: provided method", "Unity: provided + extra"]

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
for d in (DIR_PROVIDED, DIR_EXTRA):
    n = len([f for f in os.listdir(d) if f.endswith(".png")])
    assert n == T, f"{d}: PNG {n}장 != 영상 {T}프레임"


def panel(img, label, f):
    img = cv2.resize(img, (W, H))
    bar = np.full((BAR, W, 3), 255, np.uint8)
    cv2.putText(bar, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(bar, f"frame {f}  {f / fps:.2f}s", (W - 215, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def unity(d, f):
    x0, y0, x1, y1 = UNITY_CROP
    return cv2.imread(os.path.join(d, f"frame_{f:04d}.png"))[y0:y1, x0:x1]


def row(f, video_frame):
    imgs = [video_frame, unity(DIR_PROVIDED, f), unity(DIR_EXTRA, f)]
    return np.hstack([panel(im, lb, f) for im, lb in zip(imgs, LABELS)])


writer = imageio_ffmpeg.write_frames(os.path.join(OUT, "unity_compare.mp4"), (3 * W, H + BAR), fps=fps,
                                     codec="libx264", output_params=["-crf", "20"])
writer.send(None)
stills = {}
for f in range(T):
    ok, frame = cap.read()
    assert ok, f"영상 {f}프레임을 읽지 못했습니다"
    r = row(f, frame)
    writer.send(cv2.cvtColor(r, cv2.COLOR_BGR2RGB).tobytes())
    if f in STILLS:
        stills[f] = r
writer.close()
cap.release()
cv2.imwrite(os.path.join(OUT, "unity_compare_stills.png"), np.vstack([stills[f] for f in STILLS]))
print(f"saved -> {OUT}/unity_compare.mp4, unity_compare_stills.png")
