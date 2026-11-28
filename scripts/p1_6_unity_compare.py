# 보너스 시각화: 원본 영상 / Unity 캐릭터(제공된 보정) / Unity 캐릭터(제공 + 추가 보정)를 나란히 붙인다.
# Unity 캡처는 unity/MotionCapture.cs 로 만든 프레임 PNG 폴더 두 개를 쓴다 (README 참고).
# 사용법 (final_project 폴더에서):
#   python scripts/p1_6_unity_compare.py <제공된 보정 PNG 폴더> <제공+추가 PNG 폴더> [이름] [영상 경로]
# 결과: data/figures/<이름>/unity_compare.mp4 (영상 + Unity 2개),
#       unity_problem.png (보정 전 문제 장면), unity_pairs.png (같은 프레임의 보정 전/후)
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
UNITY_CROP = None  # (x0, y0, x1, y1). None 이면 캡처 화면 전체를 쓴다 (캐릭터가 위아래, 좌우로 많이 움직임)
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
    im = cv2.imread(os.path.join(d, f"frame_{f:04d}.png"))
    if UNITY_CROP is None:
        return im
    x0, y0, x1, y1 = UNITY_CROP
    return im[y0:y1, x0:x1]


def row(f, video_frame):
    imgs = [video_frame, unity(DIR_PROVIDED, f), unity(DIR_EXTRA, f)]
    return np.hstack([panel(im, lb, f) for im, lb in zip(imgs, LABELS)])


writer = imageio_ffmpeg.write_frames(os.path.join(OUT, "unity_compare.mp4"), (3 * W, H + BAR), fps=fps,
                                     codec="libx264", output_params=["-crf", "20"])
writer.send(None)
for f in range(T):
    ok, frame = cap.read()
    assert ok, f"영상 {f}프레임을 읽지 못했습니다"
    writer.send(cv2.cvtColor(row(f, frame), cv2.COLOR_BGR2RGB).tobytes())
writer.close()
cap.release()


# ---------- PPT용 정지 화면: 실제 영상 없이 Unity 캐릭터만 크게 ----------
def character_box(imgs, margin=40):
    """초록 배경, 파란 천장, 하늘색 뼈 선을 뺀 큰 덩어리(캐릭터)를 모두 담는 상자 (x0, y0, x1, y1)"""
    boxes = []
    for im in imgs:
        b, g, r = (im[:, :, c].astype(int) for c in range(3))
        m = (g - np.maximum(r, b) < 40) & ~(b > g + 20) & ~((g > r + 60) & (b > r + 60))
        # 천장 경계 같은 가는 선을 지우고, 면적이 큰 덩어리만 남긴다
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(m)
        big = [s for s in stats[1:] if s[cv2.CC_STAT_AREA] > 1500]
        assert big, "캐릭터를 찾지 못했습니다"
        boxes.append((min(s[0] for s in big), min(s[1] for s in big),
                      max(s[0] + s[2] for s in big), max(s[1] + s[3] for s in big)))
    x0, y0 = min(b[0] for b in boxes) - margin, min(b[1] for b in boxes) - margin
    x1, y1 = max(b[2] for b in boxes) + margin, max(b[3] for b in boxes) + margin
    h, w = imgs[0].shape[:2]
    return max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)


def captioned(img, caption, color=(40, 40, 40)):
    """BGR 이미지 위에 한글 제목 띠를 붙인다. RGB PIL 이미지 반환"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    out = Image.new("RGB", (pil.width, pil.height + 60), "white")
    out.paste(pil, (0, 60))
    ImageDraw.Draw(out).text((pil.width // 2, 30), caption, font=BIG, fill=color, anchor="mm")
    return out


def video_frame(f):
    """실제 영상 f 프레임에서 사람 주변(VIDEO_CROP)만 잘라 BGR 로 돌려준다"""
    cap.open(VIDEO); cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    assert ok, f"영상 {f}프레임을 읽지 못했습니다"
    x0, y0, x1, y1 = VIDEO_CROP
    return im[y0:y1, x0:x1]


def fit_height(im, h):
    return cv2.resize(im, (int(round(im.shape[1] * h / im.shape[0])), h))


def strip(cells, video=None):
    """[(BGR 이미지, 제목, 색)] 을 같은 상자로 잘라 가로로 붙인다.
    video 가 (BGR 이미지, 제목, 색) 이면 같은 높이로 맞춰 맨 앞에 붙인다 (Unity 와 대조용)"""
    x0, y0, x1, y1 = character_box([c[0] for c in cells])
    need = int(max(BIG.getlength(c[1]) for c in cells)) + 40   # 제목이 잘리지 않을 폭
    if x1 - x0 < need:
        cx, W_img = (x0 + x1) // 2, cells[0][0].shape[1]
        x0 = max(0, min(cx - need // 2, W_img - need)); x1 = x0 + need
    parts = [captioned(im[y0:y1, x0:x1], cap, col) for im, cap, col in cells]
    if video is not None:
        im, cap_, col = video
        parts.insert(0, captioned(fit_height(im, y1 - y0), cap_, col))
    out = Image.new("RGB", (sum(p.width for p in parts) + 20 * (len(parts) - 1), parts[0].height), "white")
    x = 0
    for p in parts:
        out.paste(p, (x, 0)); x += p.width + 20
    return out


def load(d, f):
    return cv2.imread(os.path.join(d, f"frame_{f:04d}.png"))


BIG = ImageFont.truetype(os.path.join(FONTS, "malgunbd.ttf"), 34)
RED = (200, 40, 40)
VIDEO_CROP = (1100, 250, 1850, 1000)   # 이 클립에서 차는 사람 주변 (x0, y0, x1, y1). 다른 영상이면 바꿀 것
GRAY_T = (40, 40, 40)
# 2쪽: 보정 전 데이터의 문제 장면. 위 = 실제 영상, 아래 = Unity (프레임: 제목)
PROBLEM = {18: "18프레임", 19: "19프레임", 20: "20프레임: 다리 뒤바뀜"}
top = strip([(video_frame(f), cap, RED if "뒤바뀜" in cap else GRAY_T) for f, cap in PROBLEM.items()])
bottom = strip([(load(DIR_PROVIDED, f), "", GRAY_T) for f in PROBLEM])
top = top.resize((bottom.width, int(top.height * bottom.width / top.width)))
both = Image.new("RGB", (bottom.width, top.height + bottom.height - 40), "white")
both.paste(top, (0, 0)); both.paste(bottom.crop((0, 60, bottom.width, bottom.height)), (0, top.height + 20))
both.save(os.path.join(OUT, "unity_problem.png"))
# 4쪽: 같은 프레임의 실제 영상 / 보정 전(제공된 보정) / 추가 보정 후
PAIRS = [20, 21]
rows = [strip([(load(DIR_PROVIDED, f), "보정 전", GRAY_T), (load(DIR_EXTRA, f), "추가 보정 후", (30, 130, 30))],
              video=(video_frame(f), "실제 영상", GRAY_T)) for f in PAIRS]
grid = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 30 * (len(rows) - 1)), "white")
y = 0
for r in rows:
    grid.paste(r, ((grid.width - r.width) // 2, y)); y += r.height + 30
grid.save(os.path.join(OUT, "unity_pairs.png"))
print(f"saved -> {OUT}/unity_compare.mp4, unity_problem.png, unity_pairs.png")
