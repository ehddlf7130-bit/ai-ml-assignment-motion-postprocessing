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
SHOW_FRAMES = [14, 20, 24]            # 뼈대 캡처할 프레임: 팔 뒤바뀜, 다리 뒤바뀜, 차는 순간
BONES = {
    "L upper arm (11-13)": (11, 13), "R upper arm (12-14)": (12, 14),
    "L thigh (23-25)": (23, 25), "R thigh (24-26)": (24, 26),
    "L shin (25-27)": (25, 27), "R shin (26-28)": (26, 28),
    "L heel (27-29)": (27, 29), "R heel (28-30)": (28, 30),
}
COLORS = {"raw": "gray", "provided": "tab:orange", "provided + extra": "tab:green"}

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
for k in ("raw", "provided"):
    s = V[k]
    axes[0].plot(t, np.minimum(s[:, 31, 1], s[:, 32, 1]), color=COLORS[k], lw=1, label=k)
    axes[1].plot(t, s[:, 23:25, 1].mean(1), color=COLORS[k], lw=1, label=k)
axes[0].set_ylabel("lowest foot height (m)"); axes[0].set_title(
    "Provided method: moves the body so the lowest foot is at height 0 in every frame")
axes[1].set_ylabel("hip height (m)"); axes[1].set_title(
    "Side effect: foot jitter becomes up/down bobbing of the whole body")
for ax in axes:
    ax.legend(loc="upper right"); ax.grid(alpha=0.3)
axes[-1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp1_provided_ground.png"), dpi=120); plt.close(fig)

# ---------- 그림 2: 관절 좌표 확대 비교 (엉덩이 기준 좌표) ----------
# (제목, 관절, 시작, 끝, 축). 축이 None 이면 가장 크게 움직이는 축
ZOOMS = [("Error: left/right legs swapped for one frame", 31, 10, 36, 1),
         ("Error: hidden left arm zigzags during the run-up", 15, 0, 30, 1),
         ("Real motion kept: follow-through of the kicking foot", 32, 28, 50, None),
         ("Side effect: backswing height of the kicking foot is lowered", 32, 10, 36, 1)]
fig, axes = plt.subplots(len(ZOOMS), 1, figsize=(12, 12))
for ax, (title, j, lo, hi, k) in zip(axes, ZOOMS):
    r = hip_centered(raw)[lo:hi, j]
    k = int(np.ptp(r, axis=0).argmax()) if k is None else k
    for name, s in V.items():
        ax.plot(t[lo:hi], hip_centered(s)[lo:hi, j, k], color=COLORS[name], lw=1.5,
                marker=".", label=name, ls="--" if name == "provided" else "-")
    shade(ax, lo, hi)
    ax.set_title(f"{title}: joint {j}, {'xyz'[k]} axis, frames {lo}-{hi - 1}", fontsize=10)
    ax.set_ylabel(f"{'xyz'[k]} (m)"); ax.grid(alpha=0.3)
axes[0].legend(loc="upper right", ncol=3)
axes[-1].set_xlabel("time (s)   red = values the extra method treated as errors")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp2_joint_zoom.png"), dpi=120); plt.close(fig)

# ---------- 그림 3: 뼈 길이 ----------
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
for i, (name, (a, b)) in enumerate(BONES.items()):
    ax = axes[i // 2]
    for k, s in V.items():
        if k != "raw":   # raw 와 provided 는 뼈 길이가 같다 (뒤꿈치 제외)
            ax.plot(t, bone(s, a, b), lw=1.2 if i % 2 == 0 else 1, color=COLORS[k],
                    ls="-" if i % 2 == 0 else ":", label=f"{name} {k}")  # 왼쪽 실선, 오른쪽 점선
for ax in axes:
    shade(ax); ax.legend(loc="upper right", fontsize=7, ncol=2); ax.grid(alpha=0.3)
    ax.set_ylabel("length (cm)")
axes[0].set_title("Bone length per frame: provided (varies) vs provided + extra (fixed)")
axes[-1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp3_bone_length.png"), dpi=120); plt.close(fig)


# ---------- 그림 4: 영상 / 보정 전 / 보정 후 뼈대 ----------
def draw_skeleton(ax, pts, title):
    p = pts[:, [0, 2, 1]]  # x, depth(z), up(y)
    for a, b in POSE_CONNECTIONS:
        leg = a in (23, 24, 25, 26, 27, 28, 29, 30) and b >= 25
        ax.plot(*p[[a, b]].T, color=("tab:red" if a % 2 else "tab:blue") if leg else "gray", lw=2)
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-1.0, 0.8)
    ax.view_init(elev=5, azim=-90); ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


fig = plt.figure(figsize=(12, 4 * len(SHOW_FRAMES)))
for r, f in enumerate(SHOW_FRAMES):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    ax = fig.add_subplot(len(SHOW_FRAMES), 3, 3 * r + 1)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.set_title(f"video frame {f} ({f / fps:.2f}s)", fontsize=9)
    draw_skeleton(fig.add_subplot(len(SHOW_FRAMES), 3, 3 * r + 2, projection="3d"),
                  hip_centered(V["provided"])[f], f"provided (same pose as raw) frame {f}")
    draw_skeleton(fig.add_subplot(len(SHOW_FRAMES), 3, 3 * r + 3, projection="3d"),
                  hip_centered(V["provided + extra"])[f], f"provided + extra frame {f}")
fig.suptitle("Video vs skeleton before/after extra post-processing. Left leg = red, right leg = blue")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "cmp4_skeleton.png"), dpi=100); plt.close(fig)
cap.release()
print(f"saved figures -> {OUT}")
