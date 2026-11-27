# 3단계 보너스: 제공된 높이 보정 앞에 추가 보정 3가지를 넣는다.
#   (1) 튄 값 제거 + 보간  (2) Savitzky-Golay 스무딩  (3) 팔다리 뼈 길이 고정  -> (4) 제공된 높이 보정
# 사용법 (final_project 폴더에서): python scripts/p1_4_extra_post_processing.py [이름]
# 결과: data/processed/<이름>_extra.npy, <이름>_extra.csv (Unity용)
import os
import sys

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, median_filter
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import create_height_corrected_target, export_unity_csv

SPIKE_WIN = 7     # 중앙값 창 (프레임). 7프레임 안에서 튀었다 돌아오는 값만 잡는다
SPIKE_MM = 100    # 중앙값에서 이만큼 벗어나면 튄 값
GAP = 9           # 같은 관절의 튄 값 사이가 이 프레임 수 이내면 그 사이도 오류로 본다
SMOOTH_WIN = 7    # Savitzky-Golay 창 (프레임, 30fps에서 0.23초)
SMOOTH_ORDER = 2

# 부모 -> 자식 순서. 몸통(어깨, 엉덩이)과 얼굴은 그대로 두고 팔다리만 고정한다
LIMB_BONES = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def find_spikes(seq):
    """(T,33) bool. 시간축 중앙값에서 SPIKE_MM 넘게 벗어난 관절 값.
    한 방향으로 계속 움직이는 진짜 빠른 동작은 중앙값과 거의 같아서 잡히지 않는다."""
    med = median_filter(seq, size=(SPIKE_WIN, 1, 1), mode="nearest")
    bad = np.linalg.norm(seq - med, axis=2) * 1000 > SPIKE_MM
    # 오류가 길면 중앙값 자체가 오염되어 중간 값을 놓친다.
    # 그래서 같은 관절의 튄 값 사이(GAP프레임 이내)를 메우고, 앞뒤 1프레임도 같이 버린다
    bad = binary_dilation(bad, structure=np.ones((GAP, 1)))
    bad = binary_erosion(bad, structure=np.ones((GAP, 1)), border_value=1)
    return binary_dilation(bad, structure=np.ones((3, 1)))


def interpolate(seq, bad):
    """튄 값을 같은 관절의 앞뒤 정상 프레임으로 선형 보간한다."""
    out = seq.copy()
    t = np.arange(len(seq))
    for j in range(seq.shape[1]):
        b = bad[:, j]
        if b.any() and not b.all():
            for k in range(3):
                out[b, j, k] = np.interp(t[b], t[~b], seq[~b, j, k])
    return out


def fix_bone_lengths(seq):
    """팔다리 뼈마다 전체 프레임의 중앙값 길이로 맞춘다. 뼈 방향은 그대로 둔다."""
    out = seq.copy()
    for a, b in LIMB_BONES:
        length = np.median(np.linalg.norm(seq[:, b] - seq[:, a], axis=1))
        d = seq[:, b] - seq[:, a]
        out[:, b] = out[:, a] + d / np.linalg.norm(d, axis=1, keepdims=True) * length
    return out


def extra_post_process(raw):
    bad = find_spikes(raw)
    seq = interpolate(raw, bad)
    seq = savgol_filter(seq, SMOOTH_WIN, SMOOTH_ORDER, axis=0)
    seq = fix_bone_lengths(seq)
    # 자체 점검: 팔다리 뼈 길이가 모든 프레임에서 같음.
    # 높이 보정 뒤에는 검사하지 않는다. 제공 코드의 0 자르기가 뒤꿈치 길이를 바꾸기 때문
    for a, b in LIMB_BONES:
        L = np.linalg.norm(seq[:, b] - seq[:, a], axis=1)
        assert L.max() - L.min() < 1e-6, (a, b, L.min(), L.max())
    return create_height_corrected_target(seq), bad


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "osa_shoot_0211_0226"
    out_dir = os.path.join(ROOT, "data", "processed")
    raw = np.load(os.path.join(out_dir, f"{name}_raw.npy")).astype(float)
    assert raw.ndim == 3 and raw.shape[1:] == (33, 3), raw.shape

    extra, bad = extra_post_process(raw)

    assert extra.shape == raw.shape and not np.isnan(extra).any()
    frames = np.where(bad.any(1))[0]
    print(f"spike values fixed: {bad.sum()} (joint x frame) in {len(frames)} frames -> {frames.tolist()}")
    np.save(os.path.join(out_dir, f"{name}_extra.npy"), extra)
    export_unity_csv(extra, os.path.join(out_dir, f"{name}_extra.csv"))


if __name__ == "__main__":
    main()
