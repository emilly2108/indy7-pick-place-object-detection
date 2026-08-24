# Indy7 Pick&Place Object Detection

Indy7을 이용한 pick&place 프로젝트에 사용하기 위해 만든 객체 인식 단계 코드입니다.
현재 공개 범위는 로봇 제어가 아니라, Intel RealSense D435i와 OpenCV를 이용해 큐브의 윗면을 검출하고 색상·크기·edge 길이를 표시하는 비전 모듈입니다.

![객체 인식 성공 화면](assets/object-detection-success.png)

## 프로젝트 상태

- 작업 기간: 2026.08.01~
- 현재 단계: pick&place에 사용할 object detection
- 후속 단계: Indy7 로봇 동작 코드와 그리퍼 연동은 이후 추가 예정

## 주요 기능

- RealSense D435i color/depth 스트림 정렬
- 검은 테이프와 색상 면을 이용한 큐브 윗면 후보 검출
- blue, green, yellow, red 색상 분류
- depth 기반 edge 길이 계산과 20mm/25mm 크기 분류
- 프레임 사이 검출 결과를 유지하는 LOCK 방식 추적
- OpenCV 화면에 색상, 크기, edge, RGB 중심값 라벨 표시

## 파일 구조

```text
.
├── cube.py                  # 모듈식 실행 진입점
├── realsense_camera.py      # RealSense 스트림 시작, depth 정렬, 실행 루프
├── cube_detector.py         # 검은 테이프/색상/depth/기하 조건 기반 후보 검출
├── cube_geometry.py         # 사각형 근사, depth 샘플링, 3D edge 길이 계산
├── cube_colors.py           # 고정 색상 프로필과 색상 마스크 생성
├── cube_display.py          # OpenCV 시각화와 라벨 렌더링
├── cube_tracking.py         # LOCK 기반 검출 결과 유지
├── cube_models.py           # Settings, ColorProfile, FaceCandidate 자료 구조
├── color.py                 # 초기 HSV 색상 검출 실험 코드
├── cube_outline_length.py   # 통합형 실험/참고 버전
└── assets/
    └── object-detection-success.png
```

## 설치

Python 3.10 이상 환경을 권장합니다.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

`pyrealsense2` 설치에는 Intel RealSense SDK 환경이 필요할 수 있습니다.

## 실행

RealSense D435i를 연결한 뒤 다음 명령으로 실행합니다.

```bash
python cube.py
```

실행 중 키 입력:

- `q`: 종료
- `r`: LOCK된 검출 결과 초기화

## 검출 흐름

1. RealSense color/depth 프레임을 같은 좌표계로 정렬합니다.
2. HSV와 gray 조건으로 검은 테이프 마스크를 만듭니다.
3. 고정 RGB/HSV 프로필로 큐브 색상 면을 분리합니다.
4. 사각형 후보의 색상 채움률, 검은 테이프 edge 지지율, depth 안정성을 확인합니다.
5. 2D 픽셀 좌표와 depth를 3D 좌표로 복원해 edge 길이를 mm 단위로 계산합니다.
6. 측정값을 20mm/25mm 후보와 비교하고 화면에 결과를 표시합니다.

## 주의 사항

- 현재 코드는 pick&place 전체 파이프라인 중 object detection 단계입니다.
- Indy7 이동, 좌표 변환, 그리퍼 제어 코드는 아직 포함하지 않았습니다.
- 실제 로봇 동작과 연결하기 전에는 카메라 좌표계, 로봇 베이스 좌표계, 그리퍼 오프셋 보정이 필요합니다.
- 조명, 카메라 거리, 큐브 표면 반사에 따라 색상/edge 임계값 조정이 필요할 수 있습니다.
