# 보너스 시각화: 수업 Viser 뷰어(PoseViser)에 세 동작을 나란히 띄우고, 브라우저 화면을 프레임마다 받아 영상으로 저장한다.
# 왼쪽부터 보정 전(원본) / 기존 코드로 보정 후 / 추가 코드로 보정 후. 빨강 = 왼쪽 팔다리, 파랑 = 오른쪽 팔다리.
# 사용법 (final_project 폴더에서): python scripts/p1_8_viser_record.py [이름]
#   실행하면 브라우저가 열린다. 브라우저 창이 연결되면 녹화를 시작하고, 끝나면 저절로 종료한다.
# 결과: data/figures/<이름>/viser_compare3.mp4 (실제 속도), viser_compare3_slow.mp4 (1/3 속도)
import os
import sys
import time
import webbrowser

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.viser_test import POSE_CONNECTIONS, PoseViser

NAME = sys.argv[1] if len(sys.argv) > 1 else "7mlc_shoot_0151_0155"
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "figures", NAME)
FPS, W, H, BAR = 29.97, 1280, 640, 64   # 높이 704: 동영상 코덱이 요구하는 16의 배수
LABELS = ["보정 전 (원본)", "기존 코드로 보정 후", "추가 코드로 보정 후"]
TITLE_COLORS = [(110, 110, 110), (230, 120, 0), (30, 140, 30)]
seqs = [np.load(os.path.join(PROC, f"{NAME}_{k}.npy")).astype(float) for k in ("raw", "target", "extra")]
# 원본은 엉덩이가 높이 0이라 바닥 밑에 묻힌다. 나란히 보기 쉽게 원본만 첫 프레임 발 높이만큼 올린다 (그 뒤 움직임은 그대로)
seqs[0] = seqs[0] - [0, np.minimum(seqs[0][0, 31, 1], seqs[0][0, 32, 1]), 0]
T = len(seqs[0])
assert all(len(s) == T for s in seqs)
GAP = 1.7   # 세 사람 사이 간격 (m)

vis = PoseViser(fps=FPS)
vis.server.scene.set_up_direction("+y")
vis.server.scene.set_background_image(np.full((4, 4, 3), 255, np.uint8))   # 흰 배경 (PPT, 영상에서 잘 보이게)
vis.pose_points.visible = False
vis.pose_lines.visible = False
RED, BLUE, GRAY = [1.0, 0.2, 0.2], [0.2, 0.5, 1.0], [0.55, 0.55, 0.55]
line_colors = np.array([[GRAY if {a, b} <= {11, 12, 23, 24} else (RED if b % 2 else BLUE)] * 2 for a, b in POSE_CONNECTIONS])
point_colors = np.array([RED if i >= 11 and i % 2 else BLUE if i >= 11 else GRAY for i in range(33)])
handles = []
for k, s in enumerate(seqs):
    dx = np.array([(k - 1) * GAP, 0, 0])
    pts = vis.server.scene.add_point_cloud(f"/p{k}", points=s[0] + dx, colors=point_colors, point_size=0.025, point_shape="circle")
    lines = vis.server.scene.add_line_segments(f"/l{k}", points=np.zeros((len(POSE_CONNECTIONS), 2, 3)),
                                               colors=line_colors, line_width=4.0)
    handles.append((s, dx, pts, lines))


def show(f):
    for s, dx, pts, lines in handles:
        p = s[f] + dx
        pts.points = p
        lines.points = np.array([[p[a], p[b]] for a, b in POSE_CONNECTIONS])


show(0)
url = f"http://localhost:{vis.server.get_port()}"
time.sleep(3)   # 예전 탭이 먼저 다시 연결되도록 기다린 뒤 새 탭을 연다
known = set(vis.server.get_clients())
print("opening", url, flush=True)
webbrowser.open(url)
# 예전에 열어 둔 Viser 탭도 같은 주소로 다시 연결된다. 숨은 탭은 화면을 그리지 않아서, 방금 연 탭(가장 늦게 연결된 것)을 쓴다
t0 = time.time()
while not set(vis.server.get_clients()) - known:
    assert time.time() - t0 < 60, "60초 안에 새 브라우저 탭이 연결되지 않았습니다"
    time.sleep(0.5)
client = vis.server.get_clients()[max(set(vis.server.get_clients()) - known)]
time.sleep(2)   # 브라우저가 장면을 다 받을 때까지 기다린다
# 데이터는 x(화면 가로)가 사람의 앞뒤라, 옆에서 보도록 깊이(z) 쪽에서 바라본다
# 시야각을 좁히고(0.65rad) 세 사람이 제목 아래(화면의 1/6, 3/6, 5/6)에 오도록 거리를 맞춘다
client.camera.fov = 0.65
client.camera.position = (0.0, 1.0, 4.0)
client.camera.look_at = (0.0, 0.75, 0.0)
client.camera.up_direction = (0.0, 1.0, 0.0)
time.sleep(1)

FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")   # shortcut: 윈도우 한글 글꼴
FONT = ImageFont.truetype(os.path.join(FONTS, "malgunbd.ttf"), 28)
SMALL = ImageFont.truetype(os.path.join(FONTS, "malgun.ttf"), 22)


def with_titles(img, f):
    out = Image.new("RGB", (W, H + BAR), "white")
    out.paste(Image.fromarray(img[:, :, :3]), (0, BAR))
    d = ImageDraw.Draw(out)
    for k, (lb, col) in enumerate(zip(LABELS, TITLE_COLORS)):
        d.text((W * (2 * k + 1) // 6, 22), lb, font=FONT, fill=col, anchor="mm")
    d.text((W - 12, 50), f"{f}프레임 · {f / FPS:.2f}초   빨강 = 왼쪽, 파랑 = 오른쪽", font=SMALL, fill=(90, 90, 90), anchor="rm")
    return np.array(out)


writers = [imageio_ffmpeg.write_frames(os.path.join(OUT, n), (W, H + BAR), fps=fps, codec="libx264", output_params=["-crf", "20"])
           for n, fps in [("viser_compare3.mp4", FPS), ("viser_compare3_slow.mp4", FPS / 3)]]
for w in writers:
    w.send(None)
for f in range(T):
    show(f)
    time.sleep(0.05)   # 브라우저에 새 좌표가 그려질 시간
    frame = with_titles(client.camera.get_render(height=H, width=W, transport_format="png", timeout=20), f)
    for w in writers:
        w.send(frame.tobytes())
for w in writers:
    w.close()
print(f"saved -> {OUT}/viser_compare3.mp4, viser_compare3_slow.mp4 ({T} frames)")
vis.server.stop()
