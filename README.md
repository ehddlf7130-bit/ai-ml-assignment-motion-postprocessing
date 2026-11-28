# Assignment 02: 3D Motion Data Post-Processing

이 저장소에서 하는 일은 네 가지입니다.

1. 축구 슈팅 영상에서 MediaPipe BlazePose로 관절 33개의 3D 좌표를 뽑습니다.
2. 뽑은 데이터의 문제를 찾습니다.
3. 수업에서 제공한 보정과 직접 만든 추가 보정을 적용합니다.
4. 보정 전과 후를 그래프와 수치로 비교합니다.

## 데이터

- **원본 영상**: <https://youtu.be/KMr2jpxmH2s>
- **사용한 구간**: 1:51.0–1:55.1 (4.1초, 123프레임, 29.97fps)
  - 옆에서 고정 카메라로 찍었고, 도움닫기부터 강하게 차는 슛, 후속 동작, 착지까지 한 번에 나옵니다.
  - 1:51.0 이전에는 사람이 화면 오른쪽 밖에 걸쳐 있습니다. 1:55.2에서는 장면이 바뀝니다. 그래서 그 사이만 잘랐습니다.
  - 저작권 때문에 원본 영상은 저장소에 올리지 않았습니다. 잘라낸 클립만 `data/raw_videos/Shoot/`에 있습니다.
- **클립의 장면 구성** (영상을 보고 확인함)

| 프레임 | 시간 | 장면 |
|---|---|---|
| 0–10 | 0.0–0.3초 | 공을 향해 달려옴 |
| 12–24 | 0.4–0.8초 | 왼발(디딤발)을 딛고 오른다리를 뒤로 뺌 |
| 약 28–32 | 0.9–1.1초 | 오른발로 공을 참 (화면이 흐려짐) |
| 32–48 | 1.1–1.6초 | 후속 동작 후 착지 |
| 56–100 | 1.9–3.3초 | 오른다리를 뒤로 뻗은 채 자세를 유지함 |
| 104–122 | 3.5–4.1초 | 두 발을 모으고 섬 |

## 폴더 구성

```
scripts/
  p1_create_raw_keypoints.py    수업 코드: 영상 -> 관절 3D 좌표 (.npz)
  p1_2_post_processing.py       수업 코드: 제공된 보정 (발 높이를 0으로 맞춤)
  p1_3_find_problems.py         문제 찾기: 떨림, 튀는 값, 뼈 길이 그래프
  p1_4_extra_post_processing.py 추가 보정 (보너스)
  p1_5_compare.py               보정 전후 비교: 그래프, 뼈대 캡처, 수치 표
  p1_6_unity_compare.py         보너스 시각화: 영상과 Unity 캐릭터 2개를 나란히 붙인 영상
  p1_7_unity_compare3.py        보너스 시각화: Unity 캐릭터 3개(보정 전/기존 보정/추가 보정)를 나란히 붙인 영상
  p1_8_viser_record.py          보너스 시각화: Viser 뼈대 3개를 나란히 띄워 녹화한 영상
report/build_report.py          보고서 PPT 만들기 (수업 템플릿에 내용, 그림, 표를 채움)
unity/MotionCapture.cs          보너스 시각화: Unity 배치 모드에서 캐릭터 동작을 프레임마다 캡처
utils/viser_test.py             수업 코드: Viser 3D 뷰어, 뼈 연결 정보
data/source/cut_clip.py         원본 영상에서 구간을 잘라내는 스크립트
data/raw_videos/Shoot/          잘라낸 클립
data/raw_keypoints/             추출한 원본 좌표 (.npz)
data/processed/                 _raw.npy (원본), _target (제공된 보정), _extra (제공 + 추가 보정)
                                .csv 는 Unity에서 읽는 파일
data/figures/7mlc_shoot_0151_0155/ 그래프와 수치 결과
```

수업 코드(`p1_create_raw_keypoints.py`, `p1_2_post_processing.py`, `utils/viser_test.py`)는 고치지 않았습니다. 추가 보정과 비교 스크립트는 수업 코드의 함수를 가져다 씁니다.

## 환경 설정

Python 3.10이 필요합니다. `mediapipe==0.10.21`의 `mp.solutions`는 Python 3.12까지만 동작합니다.

```bash
# conda를 쓰는 경우
conda env create -f environment.yml
conda activate ai_ml_final
pip install yt-dlp python-pptx

# conda 없이 venv를 쓰는 경우 (과제에 필요한 패키지만)
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install mediapipe==0.10.21 opencv-python==4.11.0.86 protobuf==4.25.3 numpy==1.26.4 scipy pandas matplotlib viser pytubefix tqdm imageio-ffmpeg yt-dlp python-pptx
```

알아 둘 점이 두 가지 있습니다.
- **Windows 콘솔에서는 수업 코드가 이모지를 출력하다 오류가 날 수 있습니다.** 그럴 때는 `PYTHONIOENCODING=utf-8`을 설정하고 실행하세요.
- **수업 코드의 YouTube 다운로드(`pytubefix 10.2.1`)는 지금 동작하지 않습니다.** YouTube가 봇으로 판단해 막기 때문입니다. 그래서 영상은 `yt-dlp`로 받았습니다.

## 실행 방법

모든 명령은 저장소 최상위 폴더에서 실행합니다. 수업 코드가 `./data/...` 상대 경로를 쓰기 때문입니다.

결과 파일은 이미 저장소에 들어 있습니다. 그래서 0–1단계는 처음부터 다시 만들 때만 실행하면 됩니다.

```bash
# 0. (선택) 원본 영상을 받아 1:51.0-1:55.1 구간 잘라내기
python -m yt_dlp -f "bv*[ext=mp4][height<=1080]" -o data/source/7mlc_shoot.mp4 https://youtu.be/KMr2jpxmH2s
python data/source/cut_clip.py data/source/7mlc_shoot.mp4 1:51.0 1:55.1 data/raw_videos/Shoot/7mlc_shoot_0151_0155.mp4

# 1. 데이터 추출: 클립 -> data/raw_keypoints/7mlc_shoot_0151_0155.npz
#    수업 코드의 main()은 YouTube에서 받은 영상 전체를 처리하므로, 추출 함수만 직접 호출한다
python -c "import sys; sys.path.insert(0, 'scripts'); from p1_create_raw_keypoints import extract_3d_keypoints, RAW_KEYPOINT_DIR; extract_3d_keypoints('data/raw_videos/Shoot/7mlc_shoot_0151_0155.mp4', RAW_KEYPOINT_DIR, '7mlc_shoot_0151_0155')"

# 2. 제공된 보정: data/processed/<이름>_raw.npy, _target.npy, _target.csv
#    끝에 Viser 3D 뷰어가 열린다. 출력된 주소를 브라우저로 열어 확인하고, Ctrl+C로 끈다
python scripts/p1_2_post_processing.py

# 3. 문제 찾기: data/figures/<이름>/fig1-4, summary.txt
python scripts/p1_3_find_problems.py

# 4. 추가 보정 (보너스): data/processed/<이름>_extra.npy, _extra.csv
python scripts/p1_4_extra_post_processing.py

# 5. 보정 전후 비교: data/figures/<이름>/cmp1-4, compare_summary.txt
python scripts/p1_5_compare.py
```

다른 영상에 쓰려면 3–5단계 스크립트에 이름을 인자로 넘기면 됩니다 (`python scripts/p1_5_compare.py <이름> [영상 경로]`). 다만 `p1_5_compare.py`의 구간 값(`STILL`, `REAL_FAST`, `SHOW_FRAMES`, `ZOOMS`)은 이 클립에 맞춘 값이라 새 영상에 맞게 바꿔야 합니다.

보정 전과 후를 Viser로 나란히 보려면 다음 명령을 실행합니다. 왼쪽이 제공된 보정, 오른쪽이 제공 + 추가 보정입니다.

```bash
python -c "import sys, numpy as np; sys.path.insert(0, '.'); from utils.viser_test import PoseViser; d = 'data/processed/7mlc_shoot_0151_0155_'; PoseViser(fps=30).play_two_sequences(np.load(d + 'target.npy'), np.load(d + 'extra.npy'))"
```

## 보고서(PPT) 만들기

`report/build_report.py`가 수업 템플릿의 안내 문구를 지우고 내용, 그림, 표를 채웁니다. 수업 템플릿 파일은 저장소에 올리지 않았습니다.

```bash
python report/build_report.py <수업 템플릿.pptx> data/figures/7mlc_shoot_0151_0155 <저장할 파일.pptx> "이름 / 학번 : 홍길동 2020000000"
```

- 마지막 인자는 표지에 들어갈 문구입니다. 빼면 "이름 / 학번 :"만 들어갑니다.
- 본문의 수치와 문장은 `compare_summary.txt`를 보고 스크립트에 직접 적은 것입니다. 보정 결과가 바뀌면 스크립트의 문장도 같이 고쳐야 합니다.

## 찾은 문제 (`p1_3_find_problems.py`)

- **좌우 뒤바뀜**: 옆에서 찍은 영상이라 왼쪽과 오른쪽 팔다리가 겹칩니다.
  - 20프레임에서 왼다리와 오른다리가 뒤바뀝니다. 영상에서는 오른다리가 뒤로 들려 있는데, 데이터는 반대로 잡았습니다.
  - 12·14·17프레임에서는 왼팔과 오른팔이 뒤바뀝니다.
- **튀는 값**: 49개 프레임에서 어떤 관절이 한 프레임에 100mm 넘게 움직였습니다. 영상과 대조해 보니 세 가지가 섞여 있었습니다.
  - 몸 뒤에 가려진 왼팔이 6–17프레임에서 프레임마다 지그재그로 튑니다.
  - 공을 차는 순간 화면이 흐려진 오른발이 21–28프레임에서 지그재그로 튑니다.
  - 나머지는 달리기, 차기, 후속 동작 같은 진짜 빠른 동작입니다.
- **뼈 길이 변화**: 오른쪽 정강이는 17.6–51.7cm, 왼쪽 허벅지는 18.8–45.4cm 사이를 오갑니다.
- **확인하지 못한 문제**: 발 미끄러짐은 확인하지 못했습니다. MediaPipe의 world 좌표는 엉덩이를 원점으로 하기 때문에, 사람이 화면 안에서 이동한 정보가 없습니다.

![문제 장면](data/figures/7mlc_shoot_0151_0155/fig4_problem_scene_1_frame20.png)

## 보정 방법

### 제공된 보정 (`p1_2_post_processing.py`)

매 프레임마다 두 발 끝(31, 32번 관절) 중 낮은 쪽의 높이가 0이 되도록 몸 전체를 위아래로 옮깁니다. 그 다음 높이가 0보다 낮은 값은 0으로 자릅니다.

### 추가 보정 (`p1_4_extra_post_processing.py`, 보너스)

제공된 보정 앞에 다음 네 단계를 넣었습니다.

0. **좌우 뒤바뀜을 되돌립니다.**
   - 매 프레임, 팔 묶음(팔꿈치, 손목, 손가락)과 다리 묶음(무릎, 발목, 뒤꿈치, 발끝)을 따로 확인합니다.
   - 좌우를 바꿨을 때 직전 프레임과의 거리가 원래 거리의 0.6배보다 작으면 좌우를 바꿔 놓습니다.
   - 결과: 팔 12·14·17프레임, 다리 20프레임을 되돌렸습니다.
1. **튄 값을 찾아 중앙값으로 바꿉니다.**
   - 각 관절의 좌표를 앞뒤 7프레임의 중앙값과 비교해서, 150mm 넘게 벗어나면 오류로 봅니다.
   - 한 방향으로 계속 움직이는 진짜 동작은 중앙값과 거의 같아서 오류로 잡히지 않습니다.
   - 같은 관절의 오류 사이가 3프레임 이내면 그 사이도 오류로 봅니다.
   - 오류로 본 값은 같은 관절의 앞뒤 5프레임 중앙값으로 바꿉니다.
   - 처음에는 앞뒤 정상 프레임을 직선으로 잇는 보간을 썼습니다. 그랬더니 Unity 캐릭터에서 차는 동작이 거의 사라졌습니다. 흐려진 21–28프레임의 백스윙(오른발을 뒤로 높이 드는 동작)이 직선으로 깎였기 때문입니다. 중앙값은 지그재그의 가운데를 따라가서, 지그재그는 없애면서 백스윙 높이는 남깁니다.
   - 처음에는 이전 클립에 맞춘 기준(100mm, 9프레임)을 썼습니다. 그랬더니 달리는 왼발의 진짜 동작까지 지워져서 기준을 높였습니다.
2. **Savitzky-Golay 필터로 떨림을 줄입니다.** 창 크기는 7프레임(0.23초), 차수는 2입니다.
3. **팔다리 뼈 길이를 고정합니다.** 뼈마다 전체 프레임의 중앙값 길이로 맞추고, 뼈의 방향은 그대로 둡니다. 몸통과 얼굴은 건드리지 않습니다.

## 결과 (`p1_5_compare.py`)

떨림은 "차고 난 뒤 자세를 유지하는 구간(60–100프레임)"에서 쟀습니다. 이 클립에는 완전히 가만히 서 있는 구간이 없기 때문입니다.

| 지표 | 원본 | 제공된 보정 | 제공 + 추가 보정 |
|---|---|---|---|
| 한 프레임에 100mm 넘게 튄 프레임 수 | 49 | 47 | **34** (대부분 진짜 빠른 동작) |
| 자세 유지 중 떨림 (전체 관절, 프레임당 이동) | 17.7mm | 18.7mm | **14.7mm** |
| 자세 유지 중 발 떨림 | 16.7mm | 16.1mm | **11.8mm** |
| 자세 유지 중 엉덩이 위아래 흔들림 | 0.03mm | 5.12mm | 3.22mm |
| 오른쪽 허벅지 길이 표준편차 | 3.38cm | 3.38cm | **0.00cm** |
| 오른쪽 정강이 길이 표준편차 | 3.94cm | 4.02cm | **0.00cm** |
| 후속 동작 오른발 최고 속도 유지율 | 100% | 100% | 89% |
| 차고 난 뒤 팔 내리는 속도 유지율 | 100% | 100% | 83% |
| 오류가 아닌 프레임에서 원본과 달라진 정도 | 0 | 0.1mm | 29mm |

전체 수치는 [`compare_summary.txt`](data/figures/7mlc_shoot_0151_0155/compare_summary.txt)에 있습니다.

### 제공된 보정이 바꾼 것

- 발은 매 프레임 바닥 높이(0)에 맞춰집니다.
- 하지만 좌우 뒤바뀜, 튀는 값, 떨림, 뼈 길이는 그대로입니다. 몸 전체를 위아래로 옮기기만 하기 때문입니다.
- 부작용이 있습니다.
  - **공을 차기 직전 0.2초(0.47–0.67초) 동안 엉덩이가 38cm 내려갑니다.** 다리 좌우가 뒤바뀐 20프레임 한 번에만 23cm가 내려갑니다. 원본이 디딤발을 실제보다 높게 잡았는데, 그 발을 바닥에 붙이면서 몸 전체를 끌어내렸기 때문입니다.
  - **발의 떨림이 몸 전체의 위아래 흔들림으로 옮겨 갑니다.** 자세 유지 구간의 엉덩이 흔들림이 0.03mm에서 5.12mm로 늘었습니다.
  - **0 아래 값을 자르면서 왼쪽 정강이 길이가 바뀝니다.** 추가 보정 뒤에도 0.20cm 남습니다.

아래 그림에서 점선은 원본을 몸 전체째 한 번만 올려 바닥에 맞춘 것이고, 주황 선은 제공된 보정(매 프레임 따로 맞춤)입니다. 원본은 엉덩이가 원점(높이 0)이라 그대로 그리면 보정 후 선과 80cm 떨어져서, 같은 높이에서 비교하려고 이렇게 그렸습니다. 두 선의 차이가 제공된 보정이 새로 만든 움직임입니다. 아래 그래프에서 원본이 평평한 이유는 MediaPipe 좌표가 엉덩이를 항상 원점에 두기 때문입니다. 보정 후 엉덩이가 흔들리는 것은 매 프레임 가장 낮은 발을 바닥에 맞추느라 몸 전체를 옮기기 때문입니다.

![제공된 보정](data/figures/7mlc_shoot_0151_0155/cmp1_provided_ground.png)

### 추가 보정이 바꾼 것

- 20프레임에서 뒤바뀌었던 다리, 지그재그로 튀던 왼팔이 제자리로 돌아왔습니다.
- 차기 직전 백스윙 높이는 원본과 거의 같게 남았고, 후속 동작과 팔 동작 같은 진짜 빠른 동작도 대부분(83–89%) 남았습니다.

![관절 좌표 확대](data/figures/7mlc_shoot_0151_0155/cmp2_joint_zoom.png)

- 팔다리 뼈 길이가 모든 프레임에서 같아졌습니다.

![뼈 길이](data/figures/7mlc_shoot_0151_0155/cmp3_bone_length.png)

- 20·24프레임에서 영상과 반대였던 다리 방향이 영상과 같아졌습니다 (가운데 줄과 아래 줄).

![뼈대 비교](data/figures/7mlc_shoot_0151_0155/cmp4_skeleton.png)

### 스무딩 강도에 따른 변화

창 크기를 키울수록 떨림은 줄지만, 빠른 동작도 같이 둔해집니다.

| 창 크기 | 떨림 (mm) | 발 떨림 (mm) | 팔 내리는 속도 유지 | 후속 동작 속도 유지 |
|---|---|---|---|---|
| 5 | 16.16 | 12.99 | 86% | 102% |
| **7 (사용)** | 14.73 | 11.84 | 83% | 89% |
| 11 | 13.14 | 10.84 | 82% | 61% |
| 21 | 11.09 | 10.77 | 73% | 50% |

## 비교 영상

보정 전(원본) / 기존 코드로 보정 후 / 추가 코드로 보정 후를 나란히 재생하는 영상입니다. 파일을 누르면 GitHub에서 바로 재생됩니다.

| 도구 | 실제 속도 | 1/3 속도 |
|---|---|---|
| Unity 캐릭터 | [unity_compare3.mp4](data/figures/7mlc_shoot_0151_0155/unity_compare3.mp4) | [unity_compare3_slow.mp4](data/figures/7mlc_shoot_0151_0155/unity_compare3_slow.mp4) |
| Viser 뼈대 | [viser_compare3.mp4](data/figures/7mlc_shoot_0151_0155/viser_compare3.mp4) | [viser_compare3_slow.mp4](data/figures/7mlc_shoot_0151_0155/viser_compare3_slow.mp4) |

- Viser 영상은 `scripts/p1_8_viser_record.py`로 만듭니다. 수업 뷰어(`PoseViser`)에 세 뼈대를 띄우고, 브라우저 화면을 프레임마다 받아 저장합니다. 빨강이 왼쪽, 파랑이 오른쪽 팔다리입니다.
- Viser 영상의 원본 뼈대는 엉덩이가 높이 0이라 바닥 밑에 묻힙니다. 그래서 나란히 보기 쉽게 첫 프레임의 발 높이만큼만 올렸습니다(움직임은 그대로).

## Unity 시각화 (보너스)

수업 Unity 프로젝트의 BlazePose 장면에서, 두 CSV의 동작을 캐릭터에 입혀 나란히 비교했습니다. 비교한 CSV는 `_target.csv`(제공된 보정)와 `_extra.csv`(제공 + 추가 보정)입니다.

- **결과 영상**: [`unity_compare.mp4`](data/figures/7mlc_shoot_0151_0155/unity_compare.mp4) (왼쪽부터 원본 영상, 제공된 보정, 제공 + 추가 보정)
- **세 가지 비교 영상**: [`unity_compare3.mp4`](data/figures/7mlc_shoot_0151_0155/unity_compare3.mp4) (실제 속도), [`unity_compare3_slow.mp4`](data/figures/7mlc_shoot_0151_0155/unity_compare3_slow.mp4) (1/3 속도). 왼쪽부터 보정 전(원본), 기존 코드로 보정 후, 추가 코드로 보정 후입니다. 보정 전 캐릭터는 엉덩이가 원점(높이 0)이라 몸 아래쪽이 바닥 밑에 묻혀 있습니다. `scripts/p1_7_unity_compare3.py`로 만듭니다.
- **실제 영상과 대조**: 아래 두 그림은 같은 프레임의 실제 영상(사람 주변만 잘라 냄)을 Unity 화면과 함께 보여 줍니다.
- **문제 장면**: 보정 전 데이터를 입힌 캐릭터는 18·19프레임까지 정상이다가, 다리 좌우가 뒤바뀐 20프레임에서 갑자기 무릎을 꿇은 듯 무너집니다.

![Unity 문제 장면](data/figures/7mlc_shoot_0151_0155/unity_problem.png)

- **보정 전후 비교**
  - 20프레임: 보정 전에는 다리 좌우가 뒤바뀌어 몸이 아래로 꺼지며 무너집니다. 추가 보정 후에는 바로 앞 19프레임의 자세가 그대로 이어집니다.
  - 21프레임: 보정 전에는 몸이 낮게 주저앉아 있습니다. 추가 보정 후에는 디딤발로 서서 오른발을 뒤로 든 백스윙 자세가 이어집니다.

![Unity 보정 전후](data/figures/7mlc_shoot_0151_0155/unity_pairs.png)

알아 둘 점이 세 가지 있습니다.
- **수업 Unity 코드는 CSV를 불러올 때 앞뒤 2프레임 이동평균을 한 번 더 적용합니다** (`BlazePoseDataFile.ImportCSVData`). 그러면 한 프레임짜리 오류(20프레임 다리 뒤바뀜)가 흐려져서 잘 안 보입니다. 그래서 캡처할 때는 `-captureNoSmooth` 옵션으로 이 평균을 건너뛰고 CSV 좌표를 그대로 입혔습니다. 수업 코드는 고치지 않았습니다.
- **Unity는 뼈의 방향과 엉덩이 위치만 캐릭터에 입힙니다.** 그래서 뼈 길이 고정의 효과는 Unity 화면에 드러나지 않습니다. 캐릭터의 뼈 길이는 모델에 고정되어 있기 때문입니다.
- **배치 모드 캡처에서는 메시 스키닝을 강제로 다시 계산해야 합니다.** 그러지 않으면 뼈는 움직여도 캐릭터 몸이 따라오지 않아 차는 동작이 거의 안 보입니다. `MotionCapture.cs`가 `SkinnedMeshRenderer.forceMatrixRecalculationPerRender`를 켜서 해결합니다.

### 만드는 방법

수업 Unity 프로젝트는 Unity 2022.3.62f3용입니다. 이 PC에는 Unity 6만 설치되어 있어서, 다음 순서로 진행했습니다.

1. 프로젝트를 복사합니다.
2. 복사본의 `Packages/manifest.json`에서 Unity 6에 없는 패키지 4개를 뺍니다: `com.unity.ide.vscode`, `com.unity.toolchain.linux-x86_64`, `com.unity.collab-proxy`, `com.unity.feature.development`.
3. 복사본을 Unity 6000.0.62f1로 엽니다. 수업 Unity 코드는 고치지 않았습니다.
4. `unity/MotionCapture.cs`를 복사본의 `Assets/Editor/`에 넣습니다.
5. 아래 명령을 CSV마다 한 번씩 실행합니다.

```bash
Unity.exe -batchmode -projectPath <Unity 프로젝트 복사본> -executeMethod MotionCapture.Run -quit -captureNoSmooth -captureSize 1920x1080 \
  -captureCsv data/processed/7mlc_shoot_0151_0155_target.csv -captureOut <PNG 폴더 1>
Unity.exe -batchmode -projectPath <Unity 프로젝트 복사본> -executeMethod MotionCapture.Run -quit -captureNoSmooth -captureSize 1920x1080 \
  -captureCsv data/processed/7mlc_shoot_0151_0155_extra.csv -captureOut <PNG 폴더 2>

python scripts/p1_6_unity_compare.py <PNG 폴더 1> <PNG 폴더 2>

# 보정 전 데이터까지 세 가지를 비교하려면 원본 CSV를 만들어 같은 방법으로 캡처한다
python -c "import sys, numpy as np; sys.path.insert(0, '.'); from scripts.p1_2_post_processing import export_unity_csv; export_unity_csv(np.load('data/processed/7mlc_shoot_0151_0155_raw.npy'), 'data/processed/7mlc_shoot_0151_0155_raw.csv')"
python scripts/p1_7_unity_compare3.py <원본 PNG 폴더> <PNG 폴더 1> <PNG 폴더 2>
```

`MotionCapture.Run`이 하는 일은 다음과 같습니다.
- Play 모드에서 인스펙터 버튼을 누르면 실행되던 수업 코드의 함수를 그대로 호출합니다: CSV 불러오기, Humanoid 뼈 연결, `UpdateBlazePose`.
- 매 프레임 Main Camera 화면을 PNG로 저장합니다.

## 남은 한계

- **다리를 쭉 펴서 차올리는 후속 동작은 원본 데이터부터 약합니다.** 영상에서는 다리를 펴서 앞으로 차올리지만, MediaPipe 데이터는 무릎이 굽고 발이 엉덩이보다 30–50cm 아래에 있습니다. 보정으로는 없는 동작을 만들 수 없습니다. Unity 안에서 재 보니 캐릭터 다리 방향은 데이터와 오차 0°로 같았습니다. 따라서 Unity가 아니라 추출 단계의 한계입니다.
- **떨림은 17% 줄었고, 빠른 동작은 일부 둔해집니다.** 팔 내리는 속도는 83%만 남았습니다. 스무딩을 세게 하면 떨림은 더 줄지만 동작이 더 둔해집니다 (위 표).
- **뼈 길이를 맞추면서 관절 위치가 바뀝니다.** 오류가 아닌 프레임에서도 평균 29mm 달라졌습니다. 좌우 위팔 길이 차이(22cm, 31cm)도 남아 있습니다. 어느 쪽이 맞는지 알 수 없어서 좌우를 억지로 맞추지 않았습니다.
- **제공된 보정의 부작용은 그대로입니다.** 몸 전체의 위아래 흔들림과 정강이 길이 변화는 추가 보정 뒤에도 남습니다. 제공된 보정을 마지막에 적용하기 때문입니다.
- **기준 값은 이 클립에 맞춰 정했습니다.** 기준은 좌우 바꿈 0.6배, 중앙값 창 7프레임, 거리 150mm, 사이 메우기 3프레임, 바꿀 값 중앙값 창 5프레임입니다. 다른 영상에서는 다시 확인해야 합니다.
