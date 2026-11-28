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
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_PROVIDED, DIR_EXTRA = sys.argv[1], sys.argv[2]
NAME = sys.argv[3] if len(sys.argv) > 3 else "7mlc_shoot_0151_0155"
VIDEO = sys.argv[4] if len(sys.argv) > 4 else os.path.join(ROOT, "data", "raw_videos", "Shoot", f"{NAME}.mp4")
OUT = os.path.join(ROOT, "data", "figures", NAME)
STILLS = [14, 20, 24]  # 팔 좌우 뒤바뀜, 다리 좌우 뒤바뀜, 차기 직전
UNITY_CROP = (0, 0, 1280, 720)  # 캐릭터가 위아래, 좌우로 많이 움직여서 1280x720 캡처 전체를 쓴다
W, H, BAR = 640, 360, 56  # 높이 416: 동영상 코덱이 요구하는 16의 배수
LABELS = ["실제 영상", "Unity: 제공된 보정", "Unity: 제공 + 추가 보정"]
# shortcut: 윈도우 한글 글꼴(맑은 고딕). 다른 OS면 설치된 한글 글꼴 경로로 바꿀 것
FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
FONT = ImageFont.truetype(os.path.join(FONTS, "malgunbd.ttf"), 24)
SMALL = ImageFont.truetype(os.path.join(FONTS, "malgun.ttf"), 18)

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
for d in (DIR_PROVIDED, DIR_EXTRA):
    n = len([f for f in os.listdir(d) if f.endswith(".png")])
    assert n == T, f"{d}: PNG {n}장 != 영상 {T}프레임"


def title_bar(label, f):
    """패널 위 흰 띠에 한글 제목과 프레임 번호를 쓴다 (OpenCV는 한글을 못 써서 PIL 사용). BGR 배열 반환"""
    bar = Image.new("RGB", (W, BAR), "white")
    d = ImageDraw.Draw(bar)
    d.text((10, 13), label, font=FONT, fill=(40, 40, 40))
    d.text((W - 10, 18), f"{f}프레임 · {f / fps:.2f}초", font=SMALL, fill=(90, 90, 90), anchor="ra")
    return cv2.cvtColor(np.array(bar), cv2.COLOR_RGB2BGR)


def panel(img, label, f):
    return np.vstack([title_bar(label, f), cv2.resize(img, (W, H))])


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
