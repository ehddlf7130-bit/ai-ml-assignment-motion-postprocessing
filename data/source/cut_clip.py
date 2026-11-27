# 사용법: python cut_clip.py <입력.mp4> <시작 mm:ss> <끝 mm:ss> <출력.mp4>
import os
import subprocess
import sys

import cv2
import imageio_ffmpeg


def to_sec(t):
    m, s = t.split(":")
    return int(m) * 60 + float(s)


def cut(src, start, end, dst):
    s, e = to_sec(start), to_sec(end)
    assert e > s, "끝 시간이 시작 시간보다 커야 합니다"
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    # 재인코딩: -c copy는 키프레임 단위로 잘려서 시작점이 어긋남
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-ss", str(s), "-i", src, "-t", str(e - s),
                    "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", dst], check=True)

    cap = cv2.VideoCapture(dst)
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    assert abs(n / fps - (e - s)) < 0.5, f"길이가 다릅니다: {n / fps:.2f}s"
    print(f"saved {dst}  fps={fps}  frames={int(n)}  sec={n / fps:.2f}")


if __name__ == "__main__":
    cut(*sys.argv[1:5])
