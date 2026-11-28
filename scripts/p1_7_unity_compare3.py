# 보너스 시각화: Unity 캐릭터 3개를 나란히 재생하는 영상 (보정 전 / 제공된 보정 후 / 제공 + 추가 보정 후).
# Unity 캡처는 unity/MotionCapture.cs 로 만든 프레임 PNG 폴더 세 개를 쓴다 (README 참고).
# 사용법 (final_project 폴더에서):
#   python scripts/p1_7_unity_compare3.py <보정 전 PNG 폴더> <제공된 보정 PNG 폴더> <제공+추가 PNG 폴더> [이름]
# 결과: data/figures/<이름>/unity_compare3.mp4 (실제 속도), unity_compare3_slow.mp4 (1/3 속도)
import os
import sys

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = sys.argv[1:4]
NAME = sys.argv[4] if len(sys.argv) > 4 else "7mlc_shoot_0151_0155"
OUT = os.path.join(ROOT, "data", "figures", NAME)
LABELS = ["보정 전 (원본)", "기존 코드로 보정 후", "추가 코드로 보정 후"]
COLORS = [(110, 110, 110), (230, 120, 0), (30, 140, 30)]
FPS, PH, BAR = 29.97, 540, 64   # 영상 fps, 패널 높이, 제목 띠 높이
# shortcut: 윈도우 한글 글꼴(맑은 고딕). 다른 OS면 설치된 한글 글꼴 경로로 바꿀 것
FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
FONT = ImageFont.truetype(os.path.join(FONTS, "malgunbd.ttf"), 30)
SMALL = ImageFont.truetype(os.path.join(FONTS, "malgun.ttf"), 22)

files = [sorted(f for f in os.listdir(d) if f.endswith(".png")) for d in DIRS]
T = len(files[0])
assert all(len(f) == T for f in files), "세 폴더의 프레임 수가 다릅니다"


def load(i, f):
    return cv2.imread(os.path.join(DIRS[i], files[i][f]))


def character_mask(im):
    """초록 배경, 파란 천장, 하늘색 뼈 선을 뺀 캐릭터 부분"""
    b, g, r = (im[:, :, c].astype(int) for c in range(3))
    m = (g - np.maximum(r, b) < 40) & ~(b > g + 20) & ~((g > r + 60) & (b > r + 60))
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


# 세 데이터, 모든 프레임에서 캐릭터가 지나간 범위를 하나로 잡아 같은 크기로 자른다
acc = np.zeros(load(0, 0).shape[:2], np.uint8)
for i in range(3):
    for f in range(0, T, 3):
        acc |= character_mask(load(i, f))
n, _, stats, _ = cv2.connectedComponentsWithStats(acc)
big = [s for s in stats[1:] if s[cv2.CC_STAT_AREA] > 1500]
assert big, "캐릭터를 찾지 못했습니다"
H_img, W_img = acc.shape
x0, y0 = max(min(s[0] for s in big) - 40, 0), max(min(s[1] for s in big) - 40, 0)
x1, y1 = min(max(s[0] + s[2] for s in big) + 40, W_img), min(max(s[1] + s[3] for s in big) + 40, H_img)
PW = int(round(PH * (x1 - x0) / (y1 - y0) / 2)) * 2   # 패널 폭 (짝수)


def panel(i, f):
    img = cv2.resize(load(i, f)[y0:y1, x0:x1], (PW, PH))
    bar = Image.new("RGB", (PW, BAR), "white")
    d = ImageDraw.Draw(bar)
    d.text((PW // 2, 22), LABELS[i], font=FONT, fill=COLORS[i], anchor="mm")
    d.text((PW // 2, 52), f"{f}프레임 · {f / FPS:.2f}초", font=SMALL, fill=(90, 90, 90), anchor="mm")
    return np.vstack([np.array(bar), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)])


def up16(v):   # 동영상 코덱이 요구하는 16의 배수로 올림
    return -(-v // 16) * 16


size = (up16(3 * PW + 2 * 10), up16(PH + BAR))
writers = [imageio_ffmpeg.write_frames(os.path.join(OUT, name), size, fps=fps, codec="libx264", output_params=["-crf", "20"])
           for name, fps in [("unity_compare3.mp4", FPS), ("unity_compare3_slow.mp4", FPS / 3)]]
for w in writers:
    w.send(None)
for f in range(T):
    frame = np.full((size[1], size[0], 3), 255, np.uint8)
    for i in range(3):
        frame[:PH + BAR, i * (PW + 10):i * (PW + 10) + PW] = panel(i, f)
    for w in writers:
        w.send(frame.tobytes())
for w in writers:
    w.close()
print(f"saved -> {OUT}/unity_compare3.mp4, unity_compare3_slow.mp4 ({T} frames, crop {x0},{y0}-{x1},{y1})")
