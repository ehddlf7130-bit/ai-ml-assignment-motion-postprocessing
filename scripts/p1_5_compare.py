# 4단계: 원본(raw) / 제공된 보정(target) / 제공 + 추가 보정(extra)을 그래프, 뼈대 캡처, 수치로 비교한다.
# 먼저 p1_2_post_processing.py 와 p1_4_extra_post_processing.py 를 실행해 둘 것.
# 사용법 (final_project 폴더에서): python scripts/p1_5_compare.py [이름] [영상 경로]
# 결과: data/figures/<이름>/cmp*.png, compare_summary.txt
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Malgun Gothic"   # shortcut: 윈도우 한글 글꼴. 다른 OS면 설치된 한글 글꼴로 바꿀 것
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 13   # PPT에 줄여 넣어도 읽히도록 크게

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.viser_test import POSE_CONNECTIONS
import scripts.p1_4_extra_post_processing as extra

NAME = sys.argv[1] if len(sys.argv) > 1 else "7mlc_shoot_0151_0155"
VIDEO = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "raw_videos", "Shoot", f"{NAME}.mp4")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "figures", NAME)
os.makedirs(OUT, exist_ok=True)

# 이 클립의 구간 (영상을 보고 정함). 다른 영상이면 바꿀 것
STILL = range(60, 101)                # 차고 난 뒤 자세를 유지하는 구간: 떨림 측정용
REAL_FAST = {"arm swing down (L wrist 15)": (15, 29, 45),  # 원본이 깨끗한(오류 없는) 빠른 동작만 쓴다
             "follow-through (R foot 32)": (32, 29, 46)}  # 지우면 안 되는 진짜 빠른 동작
SHOW_FRAMES = {14: "팔 좌우가 뒤바뀐 프레임", 20: "다리 좌우가 뒤바뀐 프레임",
               24: "차기 직전 (차는 오른다리가 뒤에 있음)"}   # 뼈대 캡처할 프레임과 장면 설명
BONES = {
    "L upper arm (11-13)": (11, 13), "R upper arm (12-14)": (12, 14),
    "L thigh (23-25)": (23, 25), "R thigh (24-26)": (24, 26),
    "L shin (25-27)": (25, 27), "R shin (26-28)": (26, 28),
    "L heel (27-29)": (27, 29), "R heel (28-30)": (28, 30),
}
COLORS = {"raw": "gray", "provided": "tab:orange", "provided + extra": "tab:green"}
LABELS = {"raw": "원본", "provided": "제공된 보정", "provided + extra": "제공 + 추가 보정"}   # 그림에 쓰는 이름
BONES_KO = {"L upper arm (11-13)": "왼쪽 위팔", "R upper arm (12-14)": "오른쪽 위팔",
            "L thigh (23-25)": "왼쪽 허벅지", "R thigh (24-26)": "오른쪽 허벅지",
            "L shin (25-27)": "왼쪽 정강이", "R shin (26-28)": "오른쪽 정강이",
            "L heel (27-29)": "왼쪽 뒤꿈치", "R heel (28-30)": "오른쪽 뒤꿈치"}
AXES = ["가로", "높이", "깊이"]

V = {k: np.load(os.path.join(PROC, f"{NAME}_{f}.npy")).astype(float)
     for k, f in [("raw", "raw"), ("provided", "target"), ("provided + extra", "extra")]}
raw = V["raw"]
assert all(v.shape == raw.shape for v in V.values())
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(raw)
T = len(raw)
t = np.arange(T) / fps
_, bad, swapped = extra.extra_post_process(raw)   # 추가 보정이 오류로 보고 고친 값, 좌우를 바꾼 프레임
bad_frames = np.where(bad.any(1))[0]


def hip_centered(s):
    return s - s[:, [23, 24]].mean(1, keepdims=True)


def step_mm(s):
    return np.linalg.norm(np.diff(s, axis=0), axis=2) * 1000   # (T-1,33)


def bone(s, a, b):
    return np.linalg.norm(s[:, a] - s[:, b], axis=1) * 100     # cm


def shade(ax, lo=0, hi=T):
    for f in bad_frames[(bad_frames >= lo) & (bad_frames < hi)]:
        ax.axvspan((f - 0.5) / fps, (f + 0.5) / fps, color="red", alpha=0.12, lw=0)


# ---------- 수치 ----------
rows = []
def metric(label, fn, unit):
    rows.append((label, [fn(v) for v in V.values()], unit))

def jitter(s, joints=slice(None)):
    return step_mm(s)[STILL[:-1]][:, joints].mean()


def peak_kept(s, j, lo, hi):
    return step_mm(hip_centered(s))[lo:hi, j].max() / step_mm(hip_centered(raw))[lo:hi, j].max() * 100


metric("frames with a jump > 100mm", lambda s: int((step_mm(s).max(1) > 100).sum()), "frames")
metric("jitter while holding pose (all joints, mean move/frame)", jitter, "mm")
metric("jitter while holding pose (feet 27-32)", lambda s: jitter(s, slice(27, 33)), "mm")
metric("hip up/down bob while holding pose (mean |dy|/frame)",
       lambda s: np.abs(np.diff(s[STILL, 23:25, 1].mean(1))).mean() * 1000, "mm")
for name, (a, b) in BONES.items():
    metric(f"bone length std: {name}", lambda s, a=a, b=b: bone(s, a, b).std(), "cm")
for name, (j, lo, hi) in REAL_FAST.items():
    metric(f"peak speed kept: {name} ({lo}-{hi})",
           lambda s, j=j, lo=lo, hi=hi: peak_kept(s, j, lo, hi), "% of raw")
good = ~bad
metric("change from raw on frames NOT marked as error (hip-centered)",
       lambda s: np.linalg.norm(hip_centered(s) - hip_centered(raw), axis=2)[good].mean() * 1000, "mm")

lines = [f"{NAME}: {T} frames. extra post-processing swapped left/right back in frames "
         f"arms {np.where(swapped[:, 0])[0].tolist()}, legs {np.where(swapped[:, 1])[0].tolist()}",
         f"and treated {bad.sum()} joint values in frames {bad_frames.tolist()} as errors",
         f"{'metric':62s} {'raw':>9s} {'provided':>9s} {'+extra':>9s}"]
for label, vals, unit in rows:
    lines.append(f"{label:62s} " + " ".join(f"{x:9.2f}" for x in vals) + f"  {unit}")

# 스무딩 창 크기를 바꾸면 떨림 감소와 빠른 동작 보존이 어떻게 맞바뀌는지 (다른 단계는 그대로)
lines += ["", "smoothing window sweep (provided + extra, only SMOOTH_WIN changed)",
          f"{'window':>6s} {'jitter all (mm)':>16s} {'jitter feet (mm)':>17s}"
          + "".join(f" {n.split(' (')[0] + ' speed kept %':>30s}" for n in REAL_FAST)]
default_win = extra.SMOOTH_WIN
for w in (5, 7, 9, 11, 15, 21):
    extra.SMOOTH_WIN = w
    s = extra.extra_post_process(raw)[0]
    lines.append(f"{w:6d} {jitter(s):16.2f} {jitter(s, slice(27, 33)):17.2f}"
                 + "".join(f" {peak_kept(s, j, lo, hi):30.0f}" for j, lo, hi in REAL_FAST.values())
                 + ("   <- used" if w == default_win else ""))
extra.SMOOTH_WIN = default_win
with open(os.path.join(OUT, "compare_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------- 그림 1: 제공된 보정이 하는 일 (발을 바닥에 맞춤) ----------
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
# 원본은 엉덩이가 높이 0이라 그대로 그리면 보정 후 선과 80cm 떨어져 따로 논다.
# 같은 높이에서 겹쳐 보이도록, 원본은 몸 전체를 한 번만(전체 프레임 발 높이 중앙값만큼) 올려서 그린다
foot_raw = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
lift = -np.median(foot_raw)
raw_label = "원본 (몸 전체를 한 번만 올려 바닥에 맞춤)"
axes[0].plot(t, foot_raw + lift, color="dimgray", lw=2, ls="--", label=raw_label)
axes[1].plot(t, raw[:, 23:25, 1].mean(1) + lift, color="dimgray", lw=2, ls="--",
             label="원본 (엉덩이가 항상 원점이라 높이 변화 없음)")
s = V["provided"]
axes[0].plot(t, np.minimum(s[:, 31, 1], s[:, 32, 1]), color=COLORS["provided"], lw=2.5, label="제공된 보정 (매 프레임 따로 맞춤)")
axes[1].plot(t, s[:, 23:25, 1].mean(1), color=COLORS["provided"], lw=2.5, label="제공된 보정 (매 프레임 따로 맞춤)")
axes[0].set_ylabel("가장 낮은 발의\n높이 (m)"); axes[0].set_title(
    "제공된 보정이 하는 일: 매 프레임 가장 낮은 발이 높이 0(바닥)에 오도록 몸 전체를 옮긴다")
axes[1].set_ylabel("엉덩이 높이 (m)"); axes[1].set_title(
    "부작용: 원본에는 없던 엉덩이 위아래 움직임이 생긴다 (발 높이가 흔들린 만큼 몸 전체를 옮기기 때문)")
hip = V["provided"][:, 23:25, 1].mean(1)
i = int(np.diff(hip).argmin()) + 1   # 한 프레임에 가장 크게 내려간 곳
axes[1].annotate(f"{t[i]:.2f}초: 한 프레임 만에 엉덩이가 {(hip[i - 1] - hip[i]) * 100:.0f}cm 내려감",
                 xy=(t[i], hip[i]), xytext=(t[i] + 0.3, hip[i] + 0.04), fontsize=14, color="tab:red",
                 arrowprops=dict(arrowstyle="->", color="tab:red"))
axes[0].legend(loc="upper right", fontsize=11); axes[1].legend(loc="lower right", fontsize=11)
for ax in axes:
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("시간 (초)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp1_provided_ground.png"), dpi=120); plt.close(fig)

# ---------- 그림 2: 관절 좌표 확대 비교 (엉덩이 기준 좌표) ----------
# (제목, 관절, 시작, 끝, 축). 축이 None 이면 가장 크게 움직이는 축
ZOOMS = [("오류: 20프레임에서 왼다리와 오른다리가 뒤바뀜 (왼발끝)", 31, 10, 36, 1),
         ("오류: 달려오는 동안 몸에 가려진 왼팔이 프레임마다 튐 (왼손목)", 15, 0, 30, 1),
         ("진짜 동작 보존: 공을 찬 뒤 오른발이 앞으로 뻗는 후속 동작 (오른발끝)", 32, 28, 50, 2),
         ("진짜 동작 보존: 차기 직전 오른발을 뒤로 높이 드는 백스윙 (오른발끝)", 32, 10, 36, 1)]
from matplotlib.patches import Patch


def draw_zoom(ax, title, j, lo, hi, k):
    r = hip_centered(raw)[lo:hi, j]
    k = int(np.ptp(r, axis=0).argmax()) if k is None else k
    # 엉덩이 기준 좌표에서는 원본과 제공된 보정이 같은 값이라 한 선으로 그린다
    ax.plot(t[lo:hi], hip_centered(V["provided"])[lo:hi, j, k], color=COLORS["provided"], lw=2,
            marker=".", label="보정 전 (원본 = 제공된 보정)")
    ax.plot(t[lo:hi], hip_centered(V["provided + extra"])[lo:hi, j, k], color=COLORS["provided + extra"],
            lw=2.5, marker=".", label="추가 보정 후")
    shade(ax, lo, hi)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles + [Patch(color="red", alpha=0.12, label="추가 보정이 오류로 보고 고친 프레임")],
              [h.get_label() for h in handles] + ["추가 보정이 오류로 보고 고친 프레임"],
              loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=11, frameon=False)  # 선을 가리지 않게 아래 바깥에
    ax.set_title(f"{title}: {AXES[k]} 좌표, {lo}–{hi - 1}프레임", fontsize=14)
    ax.set_ylabel(f"{AXES[k]} (m)"); ax.set_xlabel("시간 (초)"); ax.grid(alpha=0.3)


fig, axes = plt.subplots(len(ZOOMS), 1, figsize=(12, 15))
for ax, z in zip(axes, ZOOMS):
    draw_zoom(ax, *z)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp2_joint_zoom.png"), dpi=120); plt.close(fig)
# PPT용: 한 장씩 작은 크기로 저장해서, 슬라이드에 넣었을 때 범례와 글자가 읽히게 한다
for i, (title, *rest) in enumerate(ZOOMS, 1):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    draw_zoom(ax, title.split(" (")[0], *rest)   # 제목의 괄호(관절 이름)는 슬라이드 설명으로 대신한다
    ax.title.set_fontsize(13)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"cmp2_zoom_{i}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 그림 3: 뼈 길이 ----------
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
for i, (name, (a, b)) in enumerate(BONES.items()):
    ax = axes[i // 2]
    for k, s in V.items():
        if k != "raw":   # raw 와 provided 는 뼈 길이가 같다 (뒤꿈치 제외)
            ax.plot(t, bone(s, a, b), lw=1.2 if i % 2 == 0 else 1, color=COLORS[k],
                    ls="-" if i % 2 == 0 else ":", label=f"{BONES_KO[name]} {LABELS[k]}")  # 왼쪽 실선, 오른쪽 점선
for ax in axes:
    shade(ax); ax.legend(loc="upper right", fontsize=8, ncol=2); ax.grid(alpha=0.3)
    ax.set_ylabel("길이 (cm)")
axes[0].set_title("프레임마다 잰 뼈 길이: 제공된 보정(주황)은 계속 변하고, 제공 + 추가 보정(초록)은 일정하다")
axes[-1].set_xlabel("시간 (초)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp3_bone_length.png"), dpi=120); plt.close(fig)


# ---------- 그림 4: 영상 / 보정 전 / 보정 후 뼈대 ----------
def draw_skeleton(ax, pts, title):
    p = pts[:, [0, 2, 1]]  # x, depth(z), up(y)
    for a, b in POSE_CONNECTIONS:
        leg = a in (23, 24, 25, 26, 27, 28, 29, 30) and b >= 25
        ax.plot(*p[[a, b]].T, color=("tab:red" if a % 2 else "tab:blue") if leg else "gray", lw=2)
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-1.0, 0.8)
    ax.view_init(elev=5, azim=-90); ax.set_title(title, fontsize=14)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


fig = plt.figure(figsize=(12, 4 * len(SHOW_FRAMES)))
for r, (f, note) in enumerate(SHOW_FRAMES.items()):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    ax = fig.add_subplot(len(SHOW_FRAMES), 3, 3 * r + 1)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.set_title(f"실제 영상 {f}프레임 ({f / fps:.2f}초)\n{note}", fontsize=14)
    draw_skeleton(fig.add_subplot(len(SHOW_FRAMES), 3, 3 * r + 2, projection="3d"),
                  hip_centered(V["provided"])[f], f"제공된 보정 (원본과 같은 자세)\n{f}프레임")
    draw_skeleton(fig.add_subplot(len(SHOW_FRAMES), 3, 3 * r + 3, projection="3d"),
                  hip_centered(V["provided + extra"])[f], f"제공 + 추가 보정\n{f}프레임")
fig.suptitle("영상과 뼈대 비교: 추가 보정 전(가운데)과 후(오른쪽). 빨강 = 왼다리, 파랑 = 오른다리", fontsize=16)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp4_skeleton.png"), dpi=100); plt.close(fig)
cap.release()
print(f"saved figures -> {OUT}")
