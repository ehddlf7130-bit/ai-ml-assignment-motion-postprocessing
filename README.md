# Assignment 02: 3D Motion Data Post-Processing

이 저장소에서 하는 일은 네 가지입니다.

1. 축구 슈팅 준비 동작 영상에서 MediaPipe BlazePose로 관절 33개의 3D 좌표를 뽑습니다.
2. 뽑은 데이터의 문제를 찾습니다.
3. 수업에서 제공한 보정과 직접 만든 추가 보정을 적용합니다.
4. 보정 전과 후를 그래프와 수치로 비교합니다.

## 데이터

- **원본 영상**: <https://www.youtube.com/watch?v=BrzfmkGtnYE>
- **사용한 구간**: 2:11–2:26 (15초, 450프레임, 30fps)
  - 2:11 바로 앞에서 카메라 장면이 바뀝니다. 그 지점이 들어가면 모든 관절이 한 프레임에 105mm 튀기 때문에 그 뒤부터 잘랐습니다.
  - 저작권 때문에 원본 영상은 저장소에 올리지 않았습니다. 잘라낸 15초 클립만 `data/raw_videos/Shoot/`에 있습니다.
- **클립의 장면 구성** (영상을 보고 확인함)

| 프레임 | 시간 | 장면 |
|---|---|---|
| 0–233 | 0.0–7.8초 | 공 옆에 서 있음 |
| 234–257 | 7.8–8.6초 | 왼팔을 벌리며 발을 내딛음 (도움닫기) |
| 258–385 | 8.6–12.8초 | 오른다리를 뒤로 든 차기 직전 자세로 멈춰 있음 |
| 386–390 | 12.9–13.0초 | 빠르게 선 자세로 돌아옴 |
| 390–449 | 13.0–15.0초 | 다시 서 있음 |

공을 실제로 차는 장면은 이 클립에 없습니다.

## 폴더 구성

```
scripts/
  p1_create_raw_keypoints.py    수업 코드: 영상 -> 관절 3D 좌표 (.npz)
  p1_2_post_processing.py       수업 코드: 제공된 보정 (발 높이를 0으로 맞춤)
  p1_3_find_problems.py         문제 찾기: 떨림, 튀는 값, 뼈 길이 그래프
  p1_4_extra_post_processing.py 추가 보정 (보너스)
  p1_5_compare.py               보정 전후 비교: 그래프, 뼈대 캡처, 수치 표
  p1_6_unity_compare.py         보너스 시각화: 영상과 Unity 캐릭터 2개를 나란히 붙인 영상
unity/MotionCapture.cs          보너스 시각화: Unity 배치 모드에서 캐릭터 동작을 프레임마다 캡처
utils/viser_test.py             수업 코드: Viser 3D 뷰어, 뼈 연결 정보
data/source/cut_clip.py         원본 영상에서 구간을 잘라내는 스크립트
data/raw_videos/Shoot/          잘라낸 클립
data/raw_keypoints/             추출한 원본 좌표 (.npz)
data/processed/                 _raw.npy (원본), _target (제공된 보정), _extra (제공 + 추가 보정)
                                .csv 는 Unity에서 읽는 파일
data/figures/osa_shoot_0211_0226/ 그래프와 수치 결과
```

수업 코드(`p1_create_raw_keypoints.py`, `p1_2_post_processing.py`, `utils/viser_test.py`)는 고치지 않았습니다. 추가 보정과 비교 스크립트는 수업 코드의 함수를 가져다 씁니다.

## 환경 설정

Python 3.10이 필요합니다. `mediapipe==0.10.21`의 `mp.solutions`는 Python 3.12까지만 동작합니다.

```bash
# conda를 쓰는 경우
conda env create -f environment.yml
conda activate ai_ml_final

# conda 없이 venv를 쓰는 경우 (과제에 필요한 패키지만)
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install mediapipe==0.10.21 opencv-python==4.11.0.86 protobuf==4.25.3 numpy==1.26.4 scipy pandas matplotlib viser pytubefix tqdm imageio-ffmpeg
```

Windows 콘솔에서는 수업 코드가 이모지를 출력하다 오류가 날 수 있습니다. 그럴 때는 `PYTHONIOENCODING=utf-8`을 설정하고 실행하세요.

## 실행 방법

모든 명령은 저장소 최상위 폴더에서 실행합니다. 수업 코드가 `./data/...` 상대 경로를 쓰기 때문입니다.

결과 파일은 이미 저장소에 들어 있습니다. 그래서 0–1단계는 처음부터 다시 만들 때만 실행하면 됩니다.

```bash
# 0. (선택) 원본 영상에서 2:11-2:26 구간 잘라내기. 원본 영상은 위 주소에서 받아 data/source/osa_shoot.mp4 로 저장
python data/source/cut_clip.py data/source/osa_shoot.mp4 2:11 2:26 data/raw_videos/Shoot/osa_shoot_0211_0226.mp4

# 1. 데이터 추출: 클립 -> data/raw_keypoints/osa_shoot_0211_0226.npz
#    수업 코드의 main()은 YouTube에서 받은 영상 전체를 처리하므로, 추출 함수만 직접 호출한다
python -c "import sys; sys.path.insert(0, 'scripts'); from p1_create_raw_keypoints import extract_3d_keypoints, RAW_KEYPOINT_DIR; extract_3d_keypoints('data/raw_videos/Shoot/osa_shoot_0211_0226.mp4', RAW_KEYPOINT_DIR, 'osa_shoot_0211_0226')"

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

다른 영상에 쓰려면 3–5단계 스크립트에 이름을 인자로 넘기면 됩니다 (`python scripts/p1_5_compare.py <이름> [영상 경로]`). 다만 `p1_5_compare.py`의 구간 값(`STILL`, `REAL_FAST`, `SHOW_FRAMES`)은 이 클립에 맞춘 값이라 새 영상에 맞게 바꿔야 합니다.

## 찾은 문제 (`p1_3_find_problems.py`)

- **튀는 값**: 22개 프레임에서 어떤 관절이 한 프레임 만에 100mm 넘게 움직였습니다.
  - 영상과 대조해 보니 293–301프레임은 오류였습니다. 사람은 멈춰 있는데 좌표만 튑니다.
  - 234–237프레임의 왼손은 진짜 팔 동작에 깊이(z) 오류가 섞여 있었습니다. 왼손이 몸 뒤에 가려져서 visibility가 0.1–0.3으로 낮았습니다.
  - 240–249프레임(발 내딛기)과 386–390프레임(일어서기)은 진짜 빠른 동작이었습니다.
  - 그래서 "빠르게 움직이면 오류"라는 속도 기준 하나로는 오류만 골라낼 수 없습니다.
- **좌우 뒤바뀜**: 293·299프레임에서 왼다리와 오른다리가 뒤바뀝니다. 앞뒤 프레임에서는 계속 오른다리가 뒤에 있습니다.
- **뼈 길이 변화**: 오른쪽 허벅지가 23–41cm 사이를 오갑니다.
- **확인하기 어려웠던 문제**: 발 미끄러짐은 확인하지 못했습니다. MediaPipe의 world 좌표는 엉덩이를 원점으로 하기 때문에, 사람이 화면 안에서 이동한 정보가 없습니다.

![문제 장면](data/figures/osa_shoot_0211_0226/fig4_problem_scene_1_frame299.png)

## 보정 방법

### 제공된 보정 (`p1_2_post_processing.py`)

매 프레임마다 두 발 끝(31, 32번 관절) 중 낮은 쪽의 높이가 0이 되도록 몸 전체를 위아래로 옮깁니다. 그 다음 높이가 0보다 낮은 값은 0으로 자릅니다.

### 추가 보정 (`p1_4_extra_post_processing.py`, 보너스)

제공된 보정 앞에 다음 세 단계를 넣었습니다.

1. **튄 값을 지우고 보간합니다.**
   - 각 관절의 좌표를 앞뒤 7프레임의 중앙값과 비교해서, 100mm 넘게 벗어나면 오류로 봅니다.
   - 한 방향으로 계속 움직이는 진짜 동작은 중앙값과 거의 같아서 오류로 잡히지 않습니다.
   - 오류가 10프레임쯤 이어지면 중앙값 자체가 오염되어 중간 값을 놓칩니다. 그래서 같은 관절의 오류 사이가 9프레임 이내면 그 사이도 오류로 처리합니다.
   - 지운 값은 같은 관절의 앞뒤 정상 프레임 값으로 채웁니다.
2. **Savitzky-Golay 필터로 떨림을 줄입니다.** 창 크기는 7프레임(0.23초), 차수는 2입니다.
3. **팔다리 뼈 길이를 고정합니다.** 뼈마다 전체 프레임의 중앙값 길이로 맞추고, 뼈의 방향은 그대로 둡니다. 몸통과 얼굴은 건드리지 않습니다.

오류로 처리된 프레임은 234–237과 292–301입니다. 영상을 보고 오류라고 판단한 구간과 같습니다.

## 결과 (`p1_5_compare.py`)

| 지표 | 원본 | 제공된 보정 | 제공 + 추가 보정 |
|---|---|---|---|
| 한 프레임에 100mm 넘게 튄 프레임 수 | 22 | 22 | **10** (남은 것은 진짜 동작) |
| 서 있을 때 떨림 (전체 관절, 프레임당 이동) | 6.62mm | 6.86mm | **5.98mm** |
| 서 있을 때 엉덩이가 위아래로 흔들리는 양 | 0.01mm | 1.18mm | 1.07mm |
| 오른쪽 허벅지 길이 표준편차 | 1.97cm | 1.97cm | **0.00cm** |
| 도움닫기 발 최고 속도 유지율 | 100% | 100% | 78% |
| 일어설 때 왼손목 최고 속도 유지율 | 100% | 100% | 39% |
| 오류가 아닌 프레임에서 원본과 달라진 정도 | 0 | 0 | 16mm |

전체 수치는 [`compare_summary.txt`](data/figures/osa_shoot_0211_0226/compare_summary.txt)에 있습니다.

### 제공된 보정이 바꾼 것

- 발은 매 프레임 바닥 높이(0)에 맞춰집니다.
- 하지만 튀는 값, 떨림, 뼈 길이는 그대로입니다. 몸 전체를 위아래로 옮기기만 하기 때문입니다.
- 부작용이 두 가지 있습니다.
  - **발의 떨림이 몸 전체의 위아래 흔들림으로 옮겨 갑니다.** 엉덩이 흔들림이 0.01mm에서 1.18mm로 늘었습니다.
  - **0 아래 값을 자르는 과정에서 왼쪽 뒤꿈치 뼈 길이가 바뀝니다.** 8.2초 근처에서 4.3cm가 2cm로 줄어듭니다.

![제공된 보정](data/figures/osa_shoot_0211_0226/cmp1_provided_ground.png)

### 추가 보정이 바꾼 것

- 멈춰 있는 동안 생긴 다리 오류와 왼손 깊이 오류가 사라졌습니다.
- 도움닫기와 일어서기 같은 진짜 빠른 동작은 오류로 지워지지 않았습니다.

![관절 좌표 확대](data/figures/osa_shoot_0211_0226/cmp2_joint_zoom.png)

- 팔다리 뼈 길이가 모든 프레임에서 같아졌습니다.

![뼈 길이](data/figures/osa_shoot_0211_0226/cmp3_bone_length.png)

- 299프레임에서 뒤바뀌었던 좌우 다리가 제자리로 돌아왔습니다 (가운데 줄).

![뼈대 비교](data/figures/osa_shoot_0211_0226/cmp4_skeleton.png)

### 스무딩 강도에 따른 변화

창 크기를 키울수록 떨림은 줄지만, 빠른 동작도 같이 둔해집니다.

| 창 크기 | 떨림 (mm) | 발 떨림 (mm) | 도움닫기 속도 유지 | 일어서기 속도 유지 |
|---|---|---|---|---|
| 5 | 6.21 | 5.20 | 85% | 51% |
| **7 (사용)** | 5.98 | 4.89 | 78% | 39% |
| 11 | 5.58 | 4.38 | 71% | 32% |
| 21 | 4.80 | 3.59 | 35% | 21% |

## Unity 시각화 (보너스)

수업 Unity 프로젝트의 BlazePose 장면에서, 두 CSV의 동작을 캐릭터에 입혀 나란히 비교했습니다. 비교한 CSV는 `_target.csv`(제공된 보정)와 `_extra.csv`(제공 + 추가 보정)입니다.

- **결과 영상**: [`unity_compare.mp4`](data/figures/osa_shoot_0211_0226/unity_compare.mp4) (왼쪽부터 원본 영상, 제공된 보정, 제공 + 추가 보정)
- **확인되는 차이**: 9.7–10초(291–301프레임)에서 원본 영상 속 사람은 멈춰 있습니다.
  - 제공된 보정을 입힌 캐릭터는 이 구간에서 몸이 기울고 낮아집니다.
  - 추가 보정을 입힌 캐릭터는 같은 자세를 유지합니다.

![Unity 비교](data/figures/osa_shoot_0211_0226/unity_compare_stills.png)

알아 둘 점이 세 가지 있습니다.
- **Unity가 CSV를 불러올 때 앞뒤 2프레임 이동평균을 한 번 더 적용합니다** (`BlazePoseDataFile.ImportCSVData`). 두 CSV에 똑같이 적용되므로 비교에는 영향이 없습니다.
- **Unity는 뼈의 방향과 엉덩이 위치만 캐릭터에 입힙니다.** 그래서 뼈 길이 고정의 효과는 Unity 화면에 드러나지 않습니다. 캐릭터의 뼈 길이는 모델에 고정되어 있기 때문입니다.
- **캐릭터 자세가 원본 영상과 정확히 같지는 않습니다.** 예를 들어 뒤로 뻗은 다리가 굽혀져 보입니다. 이는 수업 Unity 코드의 리타게팅 방식에서 오는 한계입니다.

### 만드는 방법

수업 Unity 프로젝트는 Unity 2022.3.62f3용입니다. 이 PC에는 Unity 6만 설치되어 있어서, 다음 순서로 진행했습니다.

1. 프로젝트를 복사합니다.
2. 복사본의 `Packages/manifest.json`에서 Unity 6에 없는 패키지 4개를 뺍니다: `com.unity.ide.vscode`, `com.unity.toolchain.linux-x86_64`, `com.unity.collab-proxy`, `com.unity.feature.development`.
3. 복사본을 Unity 6000.0.62f1로 엽니다. 수업 Unity 코드는 고치지 않았습니다.
4. `unity/MotionCapture.cs`를 복사본의 `Assets/Editor/`에 넣습니다.
5. 아래 명령을 CSV마다 한 번씩 실행합니다.

```bash
Unity.exe -batchmode -projectPath <Unity 프로젝트 복사본> -executeMethod MotionCapture.Run -quit \
  -captureCsv data/processed/osa_shoot_0211_0226_target.csv -captureOut <PNG 폴더 1>
Unity.exe -batchmode -projectPath <Unity 프로젝트 복사본> -executeMethod MotionCapture.Run -quit \
  -captureCsv data/processed/osa_shoot_0211_0226_extra.csv -captureOut <PNG 폴더 2>

python scripts/p1_6_unity_compare.py <PNG 폴더 1> <PNG 폴더 2>
```

`MotionCapture.Run`이 하는 일은 다음과 같습니다.
- Play 모드에서 인스펙터 버튼을 누르면 실행되던 수업 코드의 함수를 그대로 호출합니다: CSV 불러오기, Humanoid 뼈 연결, `UpdateBlazePose`.
- 매 프레임 Main Camera 화면을 PNG로 저장합니다.

## 남은 한계

- **떨림은 10%만 줄었습니다.** 빠른 동작을 지키려고 스무딩을 약하게 했기 때문입니다.
- **빠른 동작이 둔해집니다.** 일어설 때 손목 속도가 39%만 남았습니다. 다만 원본의 389프레임 값(586mm)은 그 자체가 과장된 오류였을 가능성이 큽니다.
- **뼈 길이를 고치면서 관절 위치가 바뀝니다.** 오류가 아닌 프레임에서도 평균 16mm 달라졌습니다.
- **좌우 팔 길이 차이가 남아 있습니다.** 왼쪽 위팔은 20cm, 오른쪽 위팔은 30cm입니다. 어느 쪽이 맞는지 알 수 없어서 좌우를 억지로 맞추지 않았습니다.
- **제공된 보정의 부작용은 그대로입니다.** 몸 전체의 위아래 흔들림과 뒤꿈치 길이 변화는 추가 보정 뒤에도 남습니다. 제공된 보정을 마지막에 적용하기 때문입니다.
- **오류 판정 기준은 이 클립에 맞춰 정했습니다.** 기준은 중앙값 창 7프레임, 거리 100mm, 사이 메우기 9프레임입니다. 다른 영상에서는 다시 확인해야 합니다.
