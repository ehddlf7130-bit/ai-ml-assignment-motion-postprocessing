# 2단계: 보정 전(_raw.npy) 데이터에서 떨림, 튀는 값, 뼈 길이 변화를 그래프로 확인한다.
# 사용법 (final_project 폴더에서): python scripts/p1_3_find_problems.py [이름] [영상 경로]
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

NAME = sys.argv[1] if len(sys.argv) > 1 else "7mlc_shoot_0151_0155"
VIDEO = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "raw_videos", "Shoot", f"{NAME}.mp4")
RAW = os.path.join(ROOT, "data", "processed", f"{NAME}_raw.npy")
OUT = os.path.join(ROOT, "data", "figures", NAME)
SPIKE_MM = 100  # shortcut: 고정 임계값(3m/s). 빠른 실제 슈팅 영상이면 관절별 통계 기반 임계값으로 바꿀 것

JOINTS = {15: "L wrist", 16: "R wrist", 27: "L ankle", 28: "R ankle"}
BONES = {
    "L upper arm (11-13)": (11, 13), "R upper arm (12-14)": (12, 14),
    "L thigh (23-25)": (23, 25), "R thigh (24-26)": (24, 26),
    "L shin (25-27)": (25, 27), "R shin (26-28)": (26, 28),
}

os.makedirs(OUT, exist_ok=True)
seq = np.load(RAW).astype(float)  # (T,33,3), 단위 m
assert seq.ndim == 3 and seq.shape[1:] == (33, 3), seq.shape
assert not np.isnan(seq).any()
cap = cv2.VideoCapture(VIDEO)
fps, n_video = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
T = len(seq)
# 사람을 못 찾은 프레임이 있으면 키포인트 번호와 영상 프레임 번호가 어긋난다
assert T == n_video, f"키포인트 {T}프레임 != 영상 {n_video}프레임"
t = np.arange(T) / fps
report = [f"{NAME}: {T} frames, {fps:.0f} fps, {T / fps:.1f} s"]

# 프레임 사이 이동 거리 (mm), step[i] = frame i -> i+1
step = np.linalg.norm(np.diff(seq, axis=0), axis=2) * 1000
spike = step.max(1) > SPIKE_MM
spike_frames = np.where(spike)[0] + 1
report.append(f"spike frames (some joint moved > {SPIKE_MM}mm in one frame): {len(spike_frames)} -> {spike_frames.tolist()}")
for j, name in JOINTS.items():
    s = step[:, j]
    report.append(f"  {name:8s} step mean={s.mean():.1f}mm median={np.median(s):.1f}mm max={s.max():.0f}mm at frame {s.argmax() + 1}")


def shade(ax):
    for f in spike_frames:
        ax.axvspan((f - 0.5) / fps, (f + 0.5) / fps, color="red", alpha=0.15, lw=0)


# 그림 1: 손목, 발목 좌표
fig, axes = plt.subplots(len(JOINTS), 1, figsize=(12, 10), sharex=True)
for ax, (j, name) in zip(axes, JOINTS.items()):
    for k, axis in enumerate("xyz"):
        ax.plot(t, seq[:, j, k], lw=1, label=axis)
    shade(ax)
    ax.set_ylabel(f"{name}\n(m)")
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper right", ncol=3)
axes[0].set_title(f"Wrist / ankle coordinates (raw). Red = frames with a jump > {SPIKE_MM}mm")
axes[-1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_joint_coords.png"), dpi=120); plt.close(fig)

# 그림 2: 프레임마다 움직인 거리
fig, ax = plt.subplots(figsize=(12, 4))
for j, name in JOINTS.items():
    ax.plot(t[1:], step[:, j], lw=1, label=name)
ax.axhline(SPIKE_MM, color="red", ls="--", lw=1, label=f"{SPIKE_MM}mm")
ax.set_xlabel("time (s)"); ax.set_ylabel("move per frame (mm)")
ax.set_title("Distance moved between consecutive frames (raw)")
ax.legend(ncol=5); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_step_distance.png"), dpi=120); plt.close(fig)

# 그림 3: 뼈 길이
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
report.append("bone length (cm): mean / std / min / max / (max-min)/mean")
for i, (name, (a, b)) in enumerate(BONES.items()):
    L = np.linalg.norm(seq[:, a] - seq[:, b], axis=1) * 100
    axes[i // 2].plot(t, L, lw=1, label=name)
    report.append(f"  {name:20s} {L.mean():5.1f} / {L.std():4.2f} / {L.min():5.1f} / {L.max():5.1f} / {(L.max() - L.min()) / L.mean() * 100:4.1f}%")
for ax, part in zip(axes, ["upper arm", "thigh", "shin"]):
    shade(ax); ax.set_ylabel(f"{part}\nlength (cm)"); ax.legend(loc="upper right"); ax.grid(alpha=0.3)
axes[0].set_title("Bone length per frame (raw). A real bone keeps one length")
axes[-1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_bone_length.png"), dpi=120); plt.close(fig)


# 그림 4: 가장 크게 튄 두 구간의 영상 프레임과 3D 뼈대
def events(frames, gap=5):
    groups = []
    for f in frames:
        if groups and f - groups[-1][-1] <= gap:
            groups[-1].append(f)
        else:
            groups.append([f])
    return sorted(groups, key=lambda g: -step[np.array(g) - 1].max())[:2]


def draw_skeleton(ax, pts, title):
    p = pts[:, [0, 2, 1]]  # x, depth(z), up(y)
    for a, b in POSE_CONNECTIONS:
        leg = a in (23, 24, 25, 26, 27, 28, 29, 30) and b >= 25
        ax.plot(*p[[a, b]].T, color=("tab:red" if a % 2 else "tab:blue") if leg else "gray", lw=2)
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-1.0, 0.8)
    ax.view_init(elev=5, azim=-90); ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


for k, g in enumerate(events(spike_frames)):
    peak = g[int(np.argmax(step[np.array(g) - 1].max(1)))]
    show = [peak - 1, peak, peak + 1]
    fig = plt.figure(figsize=(12, 7))
    for c, f in enumerate(show):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        ax = fig.add_subplot(2, 3, c + 1)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.axis("off")
        ax.set_title(f"video frame {f} ({f / fps:.2f}s)", fontsize=9)
        draw_skeleton(fig.add_subplot(2, 3, c + 4, projection="3d"), seq[f],
                      f"keypoints frame {f}" + (f"  max jump {step[f - 1].max():.0f}mm" if f > 0 else ""))
    fig.suptitle("Problem scene: video (top) vs estimated skeleton (bottom). Left leg = red, right leg = blue")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig4_problem_scene_{k + 1}_frame{peak}.png"), dpi=110); plt.close(fig)
    report.append(f"problem scene {k + 1}: frames {g[0]}-{g[-1]}, peak at frame {peak}")

cap.release()
with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
print(f"saved figures -> {OUT}")
