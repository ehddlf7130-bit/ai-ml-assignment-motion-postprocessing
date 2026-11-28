# 3단계 보너스: 제공된 높이 보정 앞에 추가 보정 4가지를 넣는다.
#   (0) 좌우 뒤바뀜 되돌리기  (1) 튄 값을 중앙값으로 바꾸기  (2) Savitzky-Golay 스무딩  (3) 팔다리 뼈 길이 고정
#   -> (4) 제공된 높이 보정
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
SPIKE_MM = 150    # 중앙값에서 이만큼 벗어나면 튄 값. 빠른 슛 동작을 지우지 않도록 150mm
GAP = 3           # 같은 관절의 튄 값 사이가 이 프레임 수 이내면 그 사이도 오류로 본다
REPLACE_WIN = 5   # 튄 값을 바꿀 중앙값 창 (프레임)
SMOOTH_WIN = 7    # Savitzky-Golay 창 (프레임, 30fps에서 0.23초)
SMOOTH_ORDER = 2
SWAP_RATIO = 0.6  # 좌우를 바꿨을 때 이전 프레임과의 거리가 이 배수 미만이면 뒤바뀐 것으로 본다

# 좌우를 함께 바꿀 관절 묶음 (왼쪽 목록, 오른쪽 목록). 팔과 다리는 따로 판단한다
SWAP_GROUPS = [([13, 15, 17, 19, 21], [14, 16, 18, 20, 22]),   # 팔꿈치, 손목, 손가락
               ([25, 27, 29, 31], [26, 28, 30, 32])]           # 무릎, 발목, 뒤꿈치, 발끝

# 부모 -> 자식 순서. 몸통(어깨, 엉덩이)과 얼굴은 그대로 두고 팔다리만 고정한다
LIMB_BONES = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def fix_lr_swaps(seq):
    """팔, 다리 묶음마다 좌우를 바꾼 쪽이 직전(고친) 프레임과 훨씬 가까우면 좌우를 바꿔 놓는다.
    반환: 고친 좌표, (T, 묶음 수) bool (바꾼 프레임)"""
    out = seq.copy()
    swapped = np.zeros((len(seq), len(SWAP_GROUPS)), bool)
    for f in range(1, len(seq)):
        for g, (l, r) in enumerate(SWAP_GROUPS):
            prev, cur = out[f - 1], out[f]
            keep = np.linalg.norm(cur[l] - prev[l], axis=1).mean() + np.linalg.norm(cur[r] - prev[r], axis=1).mean()
            swap = np.linalg.norm(cur[r] - prev[l], axis=1).mean() + np.linalg.norm(cur[l] - prev[r], axis=1).mean()
            if swap < SWAP_RATIO * keep:
                out[f, l + r] = out[f, r + l]
                swapped[f, g] = True
    return out, swapped


def _check_fix_lr_swaps():
    """자체 점검: 일부러 한 프레임의 다리를 좌우로 바꾸면 그 프레임만 되돌려야 한다."""
    t = np.linspace(0, 1, 10)[:, None, None]
    seq = np.zeros((10, 33, 3)) + t * 0.01
    seq[:, 1::2, 0] += 0.3   # 오른쪽 관절(짝수 번호)과 왼쪽 관절(홀수 번호)을 떨어뜨려 둔다
    bad = seq.copy()
    l, r = SWAP_GROUPS[1]
    bad[4, l + r] = seq[4, r + l]
    fixed, swapped = fix_lr_swaps(bad)
    assert np.allclose(fixed, seq) and swapped.sum() == 1 and swapped[4, 1]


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


def replace_spikes(seq, bad):
    """튄 값을 같은 관절의 앞뒤 REPLACE_WIN 프레임 중앙값으로 바꾼다.
    직선 보간은 긴 오류 구간의 꼭짓점(예: 차기 직전 백스윙)을 깎아 버리지만, 중앙값은 지그재그의 가운데를 따라가서 동작의 높이가 남는다."""
    med = median_filter(seq, size=(REPLACE_WIN, 1, 1), mode="nearest")
    out = seq.copy()
    out[bad] = med[bad]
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
    """반환: 최종 좌표, 튄 값으로 본 (T,33) bool, 좌우를 바꾼 (T,묶음 수) bool"""
    seq, swapped = fix_lr_swaps(raw)
    bad = find_spikes(seq)
    seq = replace_spikes(seq, bad)
    seq = savgol_filter(seq, SMOOTH_WIN, SMOOTH_ORDER, axis=0)
    seq = fix_bone_lengths(seq)
    # 자체 점검: 팔다리 뼈 길이가 모든 프레임에서 같음.
    # 높이 보정 뒤에는 검사하지 않는다. 제공 코드의 0 자르기가 뒤꿈치 길이를 바꾸기 때문
    for a, b in LIMB_BONES:
        L = np.linalg.norm(seq[:, b] - seq[:, a], axis=1)
        assert L.max() - L.min() < 1e-6, (a, b, L.min(), L.max())
    return create_height_corrected_target(seq), bad, swapped


def main():
    _check_fix_lr_swaps()
    name = sys.argv[1] if len(sys.argv) > 1 else "7mlc_shoot_0151_0155"
    out_dir = os.path.join(ROOT, "data", "processed")
    raw = np.load(os.path.join(out_dir, f"{name}_raw.npy")).astype(float)
    assert raw.ndim == 3 and raw.shape[1:] == (33, 3), raw.shape

    extra, bad, swapped = extra_post_process(raw)

    assert extra.shape == raw.shape and not np.isnan(extra).any()
    frames = np.where(bad.any(1))[0]
    for g, part in enumerate(["arms", "legs"]):
        print(f"left/right swap fixed ({part}): frames {np.where(swapped[:, g])[0].tolist()}")
    print(f"spike values fixed: {bad.sum()} (joint x frame) in {len(frames)} frames -> {frames.tolist()}")
    np.save(os.path.join(out_dir, f"{name}_extra.npy"), extra)
    export_unity_csv(extra, os.path.join(out_dir, f"{name}_extra.csv"))


if __name__ == "__main__":
    main()
