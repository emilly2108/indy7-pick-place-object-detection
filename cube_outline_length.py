from __future__ import annotations
import math
import sys
from dataclasses import dataclass
import cv2
import numpy as np

USE_COLORS = ("blue", "green", "yellow", "red")
EXPECTED_HSV = {"blue": ((96, 116),), "green": ((62, 90),), "yellow": ((18, 38),), "red": ((0, 14), (170, 179)),}


@dataclass
class ColorProfile:
    name: str
    rgb_center: np.ndarray
    rgb_low: np.ndarray
    rgb_high: np.ndarray
    ratio_center: np.ndarray
    ratio_low: np.ndarray
    ratio_high: np.ndarray
    hue_center: int
    sat_min: int
    val_min: int


@dataclass
class FaceCandidate:
    color_name: str
    quad: np.ndarray
    depth_m: float
    depth_mad_mm: float
    edge_lengths_px: list[float]
    edge_lengths_mm: list[float]
    edge_supports: list[float]
    selected_edge: int
    raw_size_mm: float
    size_mm: float
    nearest_mm: float
    error_mm: float
    square_ratio: float
    corner_cos: float
    top_normal_z: float
    top_score: float
    center: tuple[float, float]
    locked: bool = False


@dataclass
class Settings:
    """실시간 검출에 사용하는 고정 설정 모음.

    이 프로그램은 명령줄 값을 받지 않고 파일 안의 고정 설정을 사용하며,
    사용자가 임계값을 바꾸지 않으므로 설정을 코드 안에 직접 보관한다.
    ``q``와 ``r`` 키는 설정값이 아니라 각각 종료와 LOCK 초기화 동작이다.
    """

    # 최종 크기 판정에 사용할 실제 큐브 크기와 전역 보정식
    strict_size: bool = False
    size_tolerance_mm: float = 4.0
    size_scale: float = 5.0 / 6.0
    size_offset_mm: float = 25.0 / 3.0

    # 깊이값이 유효하다고 인정할 카메라 거리 범위
    min_depth_m: float = 0.25
    max_depth_m: float = 1.5

    # 검은색 테이프 모서리를 추출하는 HSV/명도 조건과 마스크 정리값
    black_sat_max: int = 110
    black_value_max: int = 75
    black_gray_max: int = 75
    black_open_iterations: int = 1
    black_close_iterations: int = 1
    black_dilate: int = 5
    border_width: int = 7

    # 컬러 면을 네 가지 고정 색상 프로필과 비교할 때 사용하는 여유값
    runtime_hue_margin: int = 3
    max_color_ratio_score: float = 5.5
    runtime_sat_min: int = 45
    runtime_sat_drop: int = 100
    runtime_value_min: int = 30
    runtime_value_drop: int = 50
    runtime_chroma_min: int = 25

    # 색상 면 후보의 면적, 종횡비, 사각형 채움 정도 조건
    min_face_area: float = 100.0
    max_face_area_ratio: float = 0.16
    min_face_aspect: float = 0.35
    max_face_aspect: float = 2.8
    min_rect_fill: float = 0.62
    min_color_fill: float = 0.35

    # 검은 테이프가 사각형의 변을 실제로 둘러싸는지 확인하는 조건
    min_edge_support: float = 0.28
    min_supported_edges: int = 3
    min_average_support: float = 0.24

    # 면 내부의 깊이 샘플을 정리하고 신뢰도를 판단하는 조건
    face_depth_erode: int = 5
    min_depth_samples: int = 8
    max_face_depth_mad_mm: float = 15.0
    vertex_depth_radius: int = 4

    # 윗면이 정사각형에 가까운지와 카메라를 향하는지 판정하는 조건
    min_square_ratio: float = 0.55
    max_corner_cos: float = 0.58
    min_top_normal_z: float = 0.25
    min_top_score: float = 0.38
    top_group_px: float = 75.0

    # 이전 프레임의 LOCK 후보를 다음 프레임에서 다시 찾는 조건
    lock_match_px: float = 90.0
    max_cubes: int = 8


# Hue는 0과 179가 이어지는 원형 값이므로 단순한 뺄셈을 하면 빨간색 경계가
# 멀게 계산된다. 이 함수는 두 Hue 사이의 실제 최단 거리를 픽셀별로 계산한다.
def hue_distance(values: np.ndarray | int, center: int) -> np.ndarray:
    """HSV 원형 공간에서 두 Hue 사이의 최단 거리를 계산한다.
    Hue 0과 179는 실제로 서로 가까운 빨간색이므로 단순 뺄셈 대신
    ``min(diff, 180-diff)``를 사용한다.
    """
    diff = np.abs(np.asarray(values, dtype=np.int16) - int(center))
    return np.minimum(diff, 180 - diff)


# 입력 영상의 모든 픽셀이 특정 색상의 Hue 범위에 들어가는지 Boolean 배열로 만든다.
# red처럼 범위가 0을 가로지르는 색상과 조명 오차를 위한 margin을 함께 처리한다.
def hue_in_ranges(
    hue_values: np.ndarray,
    ranges: tuple[tuple[int, int], ...],
    margin: int = 0,
) -> np.ndarray:
    """각 픽셀이 지정된 Hue 구간에 포함되는지 Boolean 마스크로 반환한다.
    ``margin``은 카메라 조명 변화에 대응하기 위해 양쪽 끝을 넓히는 값이다.
    빨간색처럼 Hue 구간이 0을 지나가는 경우도 처리한다.
    """
    result = np.zeros(hue_values.shape, dtype=bool)
    for low, high in ranges:
        low = (low - margin) % 180
        high = (high + margin) % 180
        if low <= high:
            result |= (hue_values >= low) & (hue_values <= high)
        else:
            result |= (hue_values >= low) | (hue_values <= high)
    return result


# 색상 이름을 사전 HSV 범위로 바꾸고 중심 Hue와 기본 반폭을 계산한다.
# 현재 고정 프로필 생성에서는 직접 저장된 값을 사용하지만, HSV 기준을 확인할 때 쓰인다.
def expected_hue_center(color_name: str) -> tuple[int, int]:
    """색상별 사전 HSV 범위에서 기본 Hue 중심과 반폭을 반환한다."""
    ranges = EXPECTED_HSV[color_name]
    if color_name == "red":
        return 5, 9
    low, high = ranges[0]
    return (low + high) // 2, max(1, (high - low) // 2)


# 카메라 밝기가 달라져도 색상 성분을 비교할 수 있도록 RGB의 합을 기준으로 정규화한다.
# 반환값은 기존 RGB와 같은 0~255 스케일이라 이후 거리 계산에 바로 사용할 수 있다.
def rgb_to_ratio(rgb: np.ndarray) -> np.ndarray:
    values = rgb.astype(np.float32)
    total = np.maximum(values.sum(axis=-1, keepdims=True), 1.0)
    return values / total * 255.0


# 기준 이미지 파일을 다시 읽지 않고, 이전에 계산해 둔 네 색상의 RGB/비율/HSV 값을
# ColorProfile 객체로 묶는다. 이 함수는 색상 기준을 만드는 유일한 진입점이다.
def build_fixed_color_profiles() -> list[ColorProfile]:

    fixed = {
        "blue": {
            "rgb_center": (0.0, 79.0, 147.0),
            "rgb_low": (0.0, 51.0, 74.0),
            "rgb_high": (44.0, 165.0, 255.0),
            "ratio_center": (0.0, 92.880798, 161.0),
            "ratio_low": (0.0, 80.478523, 107.089104),
            "ratio_high": (51.900551, 104.156631, 172.881577),
            "hue_center": 106,
            "sat_min": 146,
            "val_min": 73,
        },
        "green": {
            "rgb_center": (0.0, 127.0, 95.0),
            "rgb_low": (0.0, 83.0, 56.0),
            "rgb_high": (30.0, 192.0, 162.0),
            "ratio_center": (0.0, 144.911896, 107.368423),
            "ratio_low": (0.0, 119.590096, 94.343811),
            "ratio_high": (32.168602, 155.621628, 120.658592),
            "hue_center": 76,
            "sat_min": 222,
            "val_min": 80,
        },
        "yellow": {
            "rgb_center": (179.0, 170.0, 46.0),
            "rgb_low": (118.0, 107.0, 23.0),
            "rgb_high": (255.0, 255.0, 146.0),
            "ratio_center": (114.041672, 109.954132, 30.800562),
            "ratio_low": (95.036697, 91.885559, 18.696156),
            "ratio_high": (123.378983, 117.75, 61.013783),
            "hue_center": 28,
            "sat_min": 113,
            "val_min": 130,
        },
        "red": {
            "rgb_center": (135.0, 36.0, 29.0),
            "rgb_low": (110.0, 23.0, 16.0),
            "rgb_high": (255.0, 98.0, 97.0),
            "ratio_center": (173.035706, 44.849247, 37.165993),
            "ratio_low": (118.253471, 34.463688, 24.651686),
            "ratio_high": (190.620117, 73.097824, 68.244186),
            "hue_center": 5,
            "sat_min": 139,
            "val_min": 119,
        },
    }

    profiles: list[ColorProfile] = []
    for name in USE_COLORS:
        values = fixed[name]
        profiles.append(
            ColorProfile(
                name=name,
                rgb_center=np.array(values["rgb_center"], dtype=np.float32),
                rgb_low=np.array(values["rgb_low"], dtype=np.float32),
                rgb_high=np.array(values["rgb_high"], dtype=np.float32),
                ratio_center=np.array(values["ratio_center"], dtype=np.float32),
                ratio_low=np.array(values["ratio_low"], dtype=np.float32),
                ratio_high=np.array(values["ratio_high"], dtype=np.float32),
                hue_center=int(values["hue_center"]),
                sat_min=int(values["sat_min"]),
                val_min=int(values["val_min"]),
            )
        )
    return profiles


# 검은 테이프를 먼저 찾는 단계다. 색상 면을 바로 찾으면 그림자나 책상 무늬가 섞일 수
# 있으므로 HSV의 낮은 밝기/채도와 Gray 조건을 동시에 적용해 테이프 후보를 만든다.
def build_black_mask(bgr: np.ndarray, args: Settings) -> np.ndarray:
    """BGR 프레임에서 검은색 테이프만 흰색으로 표시한 마스크를 만든다.

    검정색은 Hue보다 채도와 밝기가 중요하므로 HSV의 S/V와 Gray 값을
    동시에 제한한다. 작은 잡음은 open 연산으로 제거하고 끊긴 테이프는
    close 연산으로 연결한다. 반환값은 검은색 후보=255, 나머지=0이다.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    black = (
        (hsv[:, :, 1] <= args.black_sat_max)
        & (hsv[:, :, 2] <= args.black_value_max)
        & (gray <= args.black_gray_max)
    )
    mask = black.astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    if args.black_open_iterations:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=args.black_open_iterations)
    if args.black_close_iterations:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=args.black_close_iterations)
    return mask


# 고정된 네 색상 프로필을 실시간 RGB 프레임에 적용한다. 각 픽셀마다 Hue, 정규화 RGB,
# 원본 RGB 거리를 계산하고 가장 좋은 색상 하나만 label로 남겨 색상 면을 분리한다.
def build_color_mask(
    bgr: np.ndarray,
    profiles: list[ColorProfile],
    args: Settings,
) -> tuple[np.ndarray, np.ndarray]:
    """프레임의 색상 픽셀을 blue/green/yellow/red 중 하나로 분류한다.

    Hue로 1차 후보를 만든 뒤 기준 이미지에서 학습한 정규화 RGB 비율과의
    거리를 계산한다. 가장 가까운 색상만 선택하고, 채도·밝기·색차가 낮은
    픽셀은 제외하여 그림자와 회색 배경이 색상으로 인식되는 것을 줄인다.
    두 번째 반환값은 색상 번호를 담은 label map이다.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    rgb = bgr[:, :, ::-1].astype(np.float32)
    ratio = rgb_to_ratio(rgb)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    labels = np.zeros(hsv.shape[:2], dtype=np.uint8)
    best_score = np.full(hsv.shape[:2], np.inf, dtype=np.float32)

    for index, profile in enumerate(profiles, start=1):
        ranges = EXPECTED_HSV[profile.name]
        hue_ok = hue_in_ranges(hsv[:, :, 0], ranges, args.runtime_hue_margin)
        ratio_scale = np.maximum((profile.ratio_high - profile.ratio_low) * 0.5, 10.0)
        ratio_score = np.linalg.norm((ratio - profile.ratio_center) / ratio_scale, axis=2)
        rgb_scale = np.maximum((profile.rgb_high - profile.rgb_low) * 0.5, 18.0)
        rgb_score = np.linalg.norm((rgb - profile.rgb_center) / rgb_scale, axis=2)
        color_value = np.max(rgb, axis=2)
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        valid = (
            hue_ok
            & (ratio_score <= args.max_color_ratio_score)
            & (hsv[:, :, 1] >= max(args.runtime_sat_min, profile.sat_min - args.runtime_sat_drop))
            & (hsv[:, :, 2] >= max(args.runtime_value_min, profile.val_min - args.runtime_value_drop))
            & (color_value >= args.runtime_value_min)
            & (chroma >= args.runtime_chroma_min)
        )

        hue_score = hue_distance(hsv[:, :, 0], profile.hue_center).astype(np.float32)
        score = ratio_score + 0.06 * rgb_score + 0.08 * hue_score
        better = valid & (score < best_score)
        mask[better] = 255
        labels[better] = index
        best_score[better] = score[better]

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    labels[mask == 0] = 0
    return mask, labels


# contour에서 나온 네 점의 순서는 매번 달라질 수 있다. 이후 모든 변 계산이 인접한
# 네 변을 전제로 하므로 좌상단부터 일관된 순서로 재배열한다.
def order_quad_points(points: np.ndarray) -> np.ndarray:
    pts = points.reshape(-1, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    start = np.argmin(ordered[:, 0] + ordered[:, 1])
    ordered = np.roll(ordered, -start, axis=0)
    return ordered.astype(np.int32)


# 사각형 내부만 255로 채운 마스크를 만든다. 색상 영역, depth 샘플, 테이프 지지율을
# 계산할 때 관심 영역을 같은 방식으로 제한하기 위해 여러 단계에서 재사용한다.
def polygon_mask(shape: tuple[int, int], quad: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    return mask


# 복잡한 contour를 실제 측정에 사용할 네 꼭짓점으로 단순화한다. 먼저 convex hull과
# 여러 epsilon을 시도하고, 실패하면 면적 채움률이 충분한 최소 회전 사각형을 사용한다.
def contour_to_quad(contour: np.ndarray, args: Settings) -> np.ndarray | None:
    """윤곽선을 가장 가까운 볼록 사각형 네 점으로 근사한다.

    여러 epsilon으로 실제 contour를 보존해 근사하고, 네 점이 나오지 않으면
    최소 회전 사각형을 사용한다. 최소 회전 사각형은 contour가 사각형 안에
    충분히 채워질 때만 허용해 불규칙한 배경 영역을 줄인다.
    """
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    if perimeter <= 0:
        return None
    for epsilon_ratio in (0.01, 0.015, 0.025, 0.04, 0.06):
        approx = cv2.approxPolyDP(hull, epsilon_ratio * perimeter, True).reshape(-1, 2)
        if len(approx) == 4 and cv2.isContourConvex(approx.reshape(-1, 1, 2)):
            if cv2.contourArea(approx.astype(np.float32)) > 0:
                return order_quad_points(approx)

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype(np.float32)
    rect_area = cv2.contourArea(box)
    if rect_area <= 0 or cv2.contourArea(contour) / rect_area < args.min_rect_fill:
        return None
    return order_quad_points(box)


# 검은 테이프 contour는 테이프 폭까지 포함하므로 그대로 길이를 재면 크게 측정된다.
# 검은 후보 내부에서 가장 큰 색상 contour를 다시 찾아 실제 면 안쪽 사각형으로 좁힌다.
def refine_quad_from_color(
    base_quad: np.ndarray,
    color_mask: np.ndarray,
    args: Settings,
) -> np.ndarray | None:

    base_mask = polygon_mask(color_mask.shape, base_quad)
    inside_color = cv2.bitwise_and(base_mask, color_mask)
    contours, _ = cv2.findContours(inside_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < args.min_face_area:
        return None
    return contour_to_quad(contour, args)


# 검은 테이프가 닫힌 고리라면 RETR_TREE에서 테이프 안쪽이 자식 contour로 나타난다.
# 이 함수는 그 내부 빈 공간만 골라 큐브 윗면 후보의 시작점으로 반환한다.
def black_hole_contours(black_mask: np.ndarray, args: Settings) -> list[np.ndarray]:
    """검은 테이프 고리 안쪽에 있는 닫힌 영역 contour를 추출한다.

    ``RETR_TREE``가 제공하는 부모-자식 관계에서 자식 contour를 선택하면
    검은 테이프 자체가 아니라 테이프 안쪽의 색상 면 후보를 얻을 수 있다.
    면적 제한으로 작은 잡음과 화면 전체 배경 영역을 함께 제거한다.
    """
    contours, hierarchy = cv2.findContours(black_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    frame_area = black_mask.shape[0] * black_mask.shape[1]
    holes: list[np.ndarray] = []
    for index, contour in enumerate(contours):
        parent = int(hierarchy[0][index][3])
        if parent < 0:
            continue
        area = cv2.contourArea(contour)
        if args.min_face_area <= area <= frame_area * args.max_face_area_ratio:
            holes.append(contour)
    return holes


# 사각형의 네 변만 픽셀 길이로 계산한다. 대각선을 선택하지 않도록 변 인덱스를
# 0-1, 1-2, 2-3, 3-0으로 고정하며, 실제 mm 값은 depth 기반 함수에서 계산한다.
def edge_lengths_px(quad: np.ndarray) -> list[float]:
    """사각형의 네 인접 변 길이를 픽셀 단위로 계산한다.

    대각선은 계산하지 않는다. 실제 mm 길이는 depth와 카메라 내부 파라미터를
    사용하는 ``measure_quad_edges``에서 별도로 3D 거리로 계산한다.
    """
    return [
        math.dist(tuple(quad[index]), tuple(quad[(index + 1) % 4]))
        for index in range(4)
    ]


# 각 꼭짓점에서 만나는 두 변의 내적을 이용해 직각성을 검사한다. 값이 0에 가까울수록
# 정사각형에 가깝고 값이 크면 찌그러진 면이나 잘못 연결된 배경 contour일 가능성이 높다.
def quad_corner_cos(quad: np.ndarray) -> float:
    """네 꼭짓점이 직각에서 얼마나 벗어났는지 나타내는 최대 cos 값을 계산한다.

    인접 변의 내적 절댓값이 0이면 직각이고 1에 가까우면 일직선에 가깝다.
    값이 큰 후보는 찌그러진 영역이나 잘못 연결된 배경 contour로 보고 제외한다.
    """
    values = []
    for index in range(4):
        previous = quad[(index - 1) % 4].astype(np.float32) - quad[index]
        following = quad[(index + 1) % 4].astype(np.float32) - quad[index]
        denominator = np.linalg.norm(previous) * np.linalg.norm(following)
        if denominator > 0:
            values.append(abs(float(np.dot(previous, following) / denominator)))
    return max(values) if values else 1.0


# 색상 면의 네 변을 따라 검은 마스크가 얼마나 겹치는지 계산한다. 이 검사는 색상만
# 우연히 검출된 영역을 제거하고, 실제로 검은 테이프가 둘러싼 면만 통과시키는 역할을 한다.
def edge_black_support(
    quad: np.ndarray,
    black_mask: np.ndarray,
    args: Settings,
) -> list[float]:

    black_nearby = cv2.dilate(
        black_mask,
        np.ones((args.black_dilate, args.black_dilate), np.uint8),
        iterations=1,
    )
    supports: list[float] = []
    for index in range(4):
        p1 = tuple(int(v) for v in quad[index])
        p2 = tuple(int(v) for v in quad[(index + 1) % 4])
        line = np.zeros(black_mask.shape, dtype=np.uint8)
        cv2.line(line, p1, p2, 255, args.border_width)
        total = max(1, cv2.countNonZero(line))
        support = cv2.countNonZero(cv2.bitwise_and(line, black_nearby)) / total
        supports.append(float(support))
    return supports


# RealSense depth에는 0, hole, 너무 가까운 값, 너무 먼 값이 섞일 수 있다.
# 이후 중앙값 계산에 사용할 수 있는 물리적 거리 범위만 Boolean 마스크로 남긴다.
def valid_depth(depth_m: np.ndarray, args: Settings) -> np.ndarray:
    """depth 배열에서 설정한 최소~최대 거리 안의 유효 샘플만 표시한다."""
    return (
        np.isfinite(depth_m)
        & (depth_m >= args.min_depth_m)
        & (depth_m <= args.max_depth_m)
    )


# 색상 면 중앙의 depth를 대표 거리로 계산한다. 테이프 경계의 튀는 값을 피하기 위해
# 면을 erosion한 뒤 중앙값과 MAD를 함께 계산해 평평한 윗면인지 확인한다.
def face_depth(
    depth_m: np.ndarray,
    face_mask: np.ndarray,
    args: Settings,
) -> tuple[float | None, float | None]:
    """색상 면 내부의 대표 depth와 depth 불안정도(MAD)를 계산한다.

    테이프 경계의 depth는 튈 수 있으므로 면 내부를 erosion한 뒤 중앙값을
    사용한다. MAD가 크면 평평한 윗면이 아니거나 depth가 불안정한 후보로
    판단해 검출에서 제외한다.
    """
    erosion = max(1, args.face_depth_erode)
    kernel = np.ones((erosion, erosion), np.uint8)
    inner = cv2.erode(face_mask, kernel, iterations=1)
    if cv2.countNonZero(inner) < args.min_depth_samples:
        inner = face_mask
    values = depth_m[(inner > 0) & valid_depth(depth_m, args)]
    if len(values) < args.min_depth_samples:
        return None, None
    median = float(np.median(values))
    mad_mm = float(np.median(np.abs(values - median)) * 1000.0)
    return median, mad_mm


# 꼭짓점 하나의 depth를 직접 읽으면 테이프나 depth hole을 만날 수 있다. 꼭짓점 주변
# 허용 영역에서 여러 픽셀을 모으고 중앙값을 사용해 3D 끝점의 안정성을 높인다.
def sample_depth(
    depth_m: np.ndarray,
    point: np.ndarray,
    allowed_mask: np.ndarray,
    args: Settings,
) -> float | None:
    """사각형 꼭짓점 주변에서 허용된 유효 depth 중앙값을 샘플링한다.

    꼭짓점 자체는 검은 테이프와 depth hole의 영향을 받기 쉬우므로 작은
    원형 영역을 먼저 보고, 샘플이 부족하면 반경을 넓혀 재시도한다.
    """
    x = int(round(float(point[0])))
    y = int(round(float(point[1])))
    h, w = depth_m.shape[:2]
    for radius in (args.vertex_depth_radius, args.vertex_depth_radius + 2, args.vertex_depth_radius + 4):
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        circle = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
        local_allowed = allowed_mask[y0:y1, x0:x1] > 0
        local_depth = depth_m[y0:y1, x0:x1]
        keep = circle & local_allowed & valid_depth(local_depth, args)
        values = local_depth[keep]
        if len(values) >= 3:
            return float(np.median(values))
    return None


# 2D 픽셀 좌표와 해당 depth를 카메라 좌표계의 X/Y/Z 미터 단위로 복원한다.
# 이 변환이 있어 원근 때문에 달라지는 픽셀 길이를 실제 공간 거리로 비교할 수 있다.
def deproject(u: float, v: float, depth_m: float, intrinsics) -> np.ndarray:
    """RGB 픽셀 좌표와 depth를 RealSense 카메라 기준 3D 좌표로 변환한다.

    ``ppx/ppy``는 주점, ``fx/fy``는 초점거리이며 반환 단위는 미터다.
    aligned depth를 사용하므로 입력 픽셀은 color 영상 좌표와 일치한다.
    """
    return np.array(
        [
            (u - float(intrinsics.ppx)) / float(intrinsics.fx) * depth_m,
            (v - float(intrinsics.ppy)) / float(intrinsics.fy) * depth_m,
            depth_m,
        ],
        dtype=np.float32,
    )


def measure_quad_edges(
    quad: np.ndarray,
    face_mask: np.ndarray,
    depth_m: np.ndarray,
    center: np.ndarray,
    face_z: float,
    intrinsics,
    args: Settings,
) -> tuple[list[float], list[float], np.ndarray, float]:
    """윗면 사각형의 네 인접 변을 픽셀과 3D mm로 측정한다.

    각 꼭짓점을 3D로 복원한 뒤 인접한 점 사이의 유클리드 거리,
    즉 ``sqrt(dx^2 + dy^2 + dz^2)``를 계산한다. 마지막으로 두 변의
    외적에서 윗면 법선의 Z 성분을 구해 카메라를 향한 정도를 반환한다.
    """
    world_points: list[np.ndarray] = []
    for point in quad.astype(np.float32):
        inside = point * 0.86 + center * 0.14
        z = sample_depth(depth_m, inside, face_mask, args)
        world_points.append(deproject(float(point[0]), float(point[1]), z or face_z, intrinsics))

    lengths_px: list[float] = []
    lengths_mm: list[float] = []
    for index in range(4):
        p1 = quad[index].astype(np.float32)
        p2 = quad[(index + 1) % 4].astype(np.float32)
        lengths_px.append(float(np.linalg.norm(p2 - p1)))
        lengths_mm.append(float(np.linalg.norm(world_points[(index + 1) % 4] - world_points[index]) * 1000.0))

    normal = np.cross(world_points[1] - world_points[0], world_points[2] - world_points[1])
    normal_length = float(np.linalg.norm(normal))
    top_normal_z = abs(float(normal[2])) / normal_length if normal_length > 1e-9 else 0.0
    return lengths_px, lengths_mm, np.vstack(world_points), top_normal_z


# 보정된 연속 길이를 20mm/25mm 같은 기준값 중 가장 가까운 것으로 분류한다.
# 반환되는 error는 실제 측정값이 기준값에서 얼마나 떨어졌는지 나타내는 신뢰도 참고값이다.
def classify_size(size_mm: float, sizes_mm: tuple[float, ...]) -> tuple[float, float]:
    """보정된 길이를 기준 크기 목록 중 가장 가까운 값으로 분류한다."""
    nearest = min(sizes_mm, key=lambda size: abs(size - size_mm))
    return nearest, abs(nearest - size_mm)


# 사각형 내부에서 가장 많이 나온 색상 label을 해당 후보의 이름으로 변환한다.
# 면 가장자리의 일부 오분류보다 내부 다수 픽셀을 우선해 색상 이름을 안정화한다.
def color_name_for_component(
    component_mask: np.ndarray,
    label_map: np.ndarray,
    profiles: list[ColorProfile],
) -> str:
    """사각형 내부 label 중 가장 많이 나타난 색상 이름을 반환한다."""
    labels = label_map[component_mask > 0]
    labels = labels[labels > 0]
    if len(labels) == 0:
        return "unknown"
    value, count = np.unique(labels, return_counts=True)
    index = int(value[np.argmax(count)]) - 1
    return profiles[index].name if 0 <= index < len(profiles) else "unknown"


# 한 큐브에서 검은 고리 contour와 색상 contour가 중복으로 후보를 만들 수 있다.
# 중심 위치와 픽셀 크기로 같은 큐브를 묶은 뒤 가장 윗면다운 후보 하나만 남긴다.
def select_top_faces(candidates: list[FaceCandidate], args: Settings) -> list[FaceCandidate]:
    """같은 큐브에서 중복 검출된 후보 중 윗면 하나만 남긴다.

    중심점과 픽셀 크기가 가까운 후보를 같은 그룹으로 묶고, 각 그룹에서
    정사각형에 가깝고 카메라를 향한 정도를 나타내는 ``top_score``가 가장
    높은 후보를 선택한다.
    """
    groups: list[list[FaceCandidate]] = []
    for candidate in candidates:
        candidate_edge_px = float(np.median(candidate.edge_lengths_px))
        placed = False
        for group in groups:
            group_center = np.mean([item.center for item in group], axis=0)
            group_edge_px = float(np.median([np.median(item.edge_lengths_px) for item in group]))
            radius = min(args.top_group_px, max(candidate_edge_px, group_edge_px) * 0.95)
            if math.dist(candidate.center, tuple(group_center)) <= radius:
                group.append(candidate)
                placed = True
                break
        if not placed:
            groups.append([candidate])

    selected = [max(group, key=lambda item: item.top_score) for group in groups]
    selected.sort(key=lambda item: item.top_score, reverse=True)
    return selected


# 매 프레임 검출 결과를 이전 결과와 색상/중심/크기로 연결한다. 일시적으로 검출이
# 끊긴 경우에도 이전 후보를 유지하고, r 키가 눌릴 때까지 화면에서 사라지지 않게 한다.
def update_locked_faces(
    locked_faces: list[FaceCandidate],
    detected_faces: list[FaceCandidate],
    args: Settings,
) -> list[FaceCandidate]:

    used_locked: set[int] = set()
    for detected in detected_faces:
        detected.locked = True
        best_index = None
        best_distance = float("inf")
        detected_size = float(np.median(detected.edge_lengths_px))
        for index, previous in enumerate(locked_faces):
            if index in used_locked or previous.color_name != detected.color_name:
                continue
            previous_size = float(np.median(previous.edge_lengths_px))
            radius = max(args.lock_match_px, (detected_size + previous_size) * 0.9)
            distance = math.dist(detected.center, previous.center)
            if distance <= radius and distance < best_distance:
                best_index = index
                best_distance = distance
        if best_index is None:
            if len(locked_faces) < args.max_cubes:
                locked_faces.append(detected)
        else:
            locked_faces[best_index] = detected
            used_locked.add(best_index)

    for face in locked_faces:
        face.locked = True
    return locked_faces[: args.max_cubes]


# 한 프레임의 핵심 파이프라인이다. 검은 고리 -> 색상 면 -> 테이프 지지율 -> depth
# 안정성 -> 윗면 기하 -> 3D 인접 변 측정 -> 20/25mm 분류 순서로 후보를 검증한다.
def build_face_candidates(
    bgr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics,
    profiles: list[ColorProfile],
    black_mask: np.ndarray,
    args: Settings,
) -> tuple[list[FaceCandidate], np.ndarray]:

    color_mask, label_map = build_color_mask(bgr, profiles, args)
    contours = black_hole_contours(black_mask, args)
    color_contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours.extend(color_contours)
    candidates: list[FaceCandidate] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < args.min_face_area or area > bgr.shape[0] * bgr.shape[1] * args.max_face_area_ratio:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        aspect = width / max(1, height)
        if aspect < args.min_face_aspect or aspect > args.max_face_aspect:
            continue
        base_quad = contour_to_quad(contour, args)
        if base_quad is None:
            continue
        quad = refine_quad_from_color(base_quad, color_mask, args)
        if quad is None:
            continue

        quad_mask = polygon_mask(color_mask.shape, quad)
        overlap = cv2.countNonZero(cv2.bitwise_and(quad_mask, color_mask)) / max(1, cv2.countNonZero(quad_mask))
        if overlap < args.min_color_fill:
            continue

        supports = edge_black_support(quad, black_mask, args)
        supported = sum(value >= args.min_edge_support for value in supports)
        if supported < args.min_supported_edges or float(np.mean(supports)) < args.min_average_support:
            continue

        face_mask = cv2.bitwise_and(quad_mask, color_mask)
        face_z, depth_mad_mm = face_depth(depth_m, face_mask, args)
        if face_z is None or depth_mad_mm is None or depth_mad_mm > args.max_face_depth_mad_mm:
            continue

        center_moments = cv2.moments(quad_mask)
        if center_moments["m00"]:
            center = np.array(
                [center_moments["m10"] / center_moments["m00"], center_moments["m01"] / center_moments["m00"]],
                dtype=np.float32,
            )
        else:
            center = np.array([x + width * 0.5, y + height * 0.5], dtype=np.float32)

        lengths_px, lengths_mm, _, top_normal_z = measure_quad_edges(
            quad,
            face_mask,
            depth_m,
            center,
            face_z,
            intrinsics,
            args,
        )
        square_ratio = min(lengths_px) / max(lengths_px)
        corner_cos = quad_corner_cos(quad)
        if (
            square_ratio < args.min_square_ratio
            or corner_cos > args.max_corner_cos
            or top_normal_z < args.min_top_normal_z
        ):
            continue

        angle_score = max(0.0, 1.0 - corner_cos / max(args.max_corner_cos, 1e-6))
        top_score = square_ratio * angle_score * (0.5 + 0.5 * top_normal_z)
        if top_score < args.min_top_score:
            continue

        supported_edges = [
            index for index, support in enumerate(supports)
            if support >= args.min_edge_support
        ]
        if len(supported_edges) < 2:
            supported_edges = list(range(4))
        supported_lengths = [lengths_mm[index] for index in supported_edges]
        raw_size_mm = float(np.median(supported_lengths))
        selected_edge = min(
            supported_edges,
            key=lambda index: abs(lengths_mm[index] - raw_size_mm),
        )
        size_mm = raw_size_mm * args.size_scale + args.size_offset_mm
        nearest_mm, error_mm = classify_size(size_mm, (20.0, 25.0))
        if args.strict_size and error_mm > args.size_tolerance_mm:
            continue

        component_mask = cv2.bitwise_and(quad_mask, color_mask)
        candidates.append(
            FaceCandidate(
                color_name=color_name_for_component(component_mask, label_map, profiles),
                quad=quad,
                depth_m=face_z,
                depth_mad_mm=depth_mad_mm,
                edge_lengths_px=lengths_px,
                edge_lengths_mm=lengths_mm,
                edge_supports=supports,
                selected_edge=selected_edge,
                raw_size_mm=raw_size_mm,
                size_mm=size_mm,
                nearest_mm=nearest_mm,
                error_mm=error_mm,
                square_ratio=square_ratio,
                corner_cos=corner_cos,
                top_normal_z=top_normal_z,
                top_score=top_score,
                center=(float(center[0]), float(center[1])),
            )
        )

    return select_top_faces(candidates, args)[: args.max_cubes], color_mask


# OpenCV 글자는 배경이 밝으면 잘 보이지 않으므로 검은 사각형을 먼저 그리고 텍스트를
# 여러 줄로 출력한다. 화면 가장자리에서 라벨이 잘리지 않도록 좌표도 영상 크기에 맞춘다.
def draw_label(image: np.ndarray, text: str, xy: tuple[int, int], color: tuple[int, int, int]) -> None:

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.46
    thickness = 1
    lines = text.split("  ")
    sizes = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
    width = max(size[0][0] for size in sizes)
    line_height = max(size[0][1] for size in sizes)
    total_height = len(lines) * line_height + (len(lines) - 1) * 3
    x = min(max(4, xy[0]), max(4, image.shape[1] - width - 8))
    y = min(max(total_height + 8, xy[1]), image.shape[0] - 8)
    top = y - total_height - 5
    cv2.rectangle(image, (x - 3, top), (x + width + 4, y + 4), (0, 0, 0), -1)
    line_y = top + line_height + 1
    for line in lines:
        cv2.putText(image, line, (x, line_y), font, scale, color, thickness, cv2.LINE_AA)
        line_y += line_height + 3


# 검출 결과를 원본 RGB 영상에 겹쳐 보여주는 표시 전용 함수다. 이 함수는 검출이나
# 측정값을 바꾸지 않고 사각형, 선택된 변, 라벨, LOCK 상태만 그린다.
def render_output(
    bgr: np.ndarray,
    candidates: list[FaceCandidate],
    profiles: list[ColorProfile],
) -> np.ndarray:

    output = bgr.copy()
    color_draw = {
        "blue": (255, 80, 0),
        "green": (0, 220, 0),
        "yellow": (0, 220, 255),
        "red": (0, 0, 255),
    }
    profile_map = {profile.name: profile for profile in profiles}
    for number, candidate in enumerate(candidates, start=1):
        draw_color = color_draw.get(candidate.color_name, (255, 255, 255))
        quad = candidate.quad.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(output, [quad], True, draw_color, 2, cv2.LINE_AA)

        selected = candidate.selected_edge
        p1 = tuple(int(v) for v in candidate.quad[selected])
        p2 = tuple(int(v) for v in candidate.quad[(selected + 1) % 4])
        cv2.line(output, p1, p2, (0, 0, 255), 4, cv2.LINE_AA)
        cv2.circle(output, p1, 4, (0, 0, 255), -1)
        cv2.circle(output, p2, 4, (0, 0, 255), -1)

        anchor_index = int(np.argmin(candidate.quad[:, 0] + candidate.quad[:, 1]))
        anchor = tuple(int(v) for v in candidate.quad[anchor_index])
        profile = profile_map.get(candidate.color_name)
        if profile is None:
            rgb_center_text = "unknown"
        else:
            rgb_center = tuple(int(round(value)) for value in profile.rgb_center)
            rgb_center_text = f"({rgb_center[0]},{rgb_center[1]},{rgb_center[2]})"
        label = (
            f"#{number} {candidate.color_name}  {candidate.nearest_mm:g}mm"
            f"  edge={candidate.size_mm:.1f}mm  RGBc={rgb_center_text}"
        )
        draw_label(output, label, (anchor[0], max(28, anchor[1] - 5)), draw_color)

    return output


# D435i의 color/depth 스트림을 같은 해상도와 FPS로 시작한다. 지정 해상도가
# 지원되지 않으면 안정적인 640x480@30 설정으로 한 번 재시도한다.
def start_pipeline(rs):
    """D435i를 고정된 640x480@30 스트림으로 시작한다."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    try:
        pipeline.start(config)
    except RuntimeError as exc:
        print(f"Could not start 640x480@30: {exc}", file=sys.stderr)
        raise
    return pipeline


# RealSense raw depth는 센서 단위로 저장되므로 get_units를 곱해 미터 배열로 바꾼다.
# 이후 deproject와 3D 거리 계산은 모두 이 미터 단위를 기준으로 동작한다.
def depth_frame_to_m(depth_frame) -> np.ndarray:
    """RealSense depth 원시값을 미터 단위의 float 배열로 변환한다."""
    raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)
    try:
        units = float(depth_frame.get_units())
    except AttributeError:
        units = 0.001
    return raw * units


# 카메라를 열고 프레임을 반복 처리하는 실제 실행 함수다. color/depth를 정렬한 뒤
# 검출, LOCK 갱신, 화면 표시를 반복하며 q는 종료하고 r은 LOCK 목록을 비운다.
def run_realsense(args: Settings, profiles: list[ColorProfile]) -> int:

    try:
        import pyrealsense2 as rs
    except ImportError:
        print("pyrealsense2 is not installed. Install the Intel RealSense SDK Python package.", file=sys.stderr)
        return 2

    try:
        pipeline = start_pipeline(rs)
    except RuntimeError:
        return 2
    align = rs.align(rs.stream.color)
    window_name = "D435i cube top face detector"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    print("Started. q=quit, r=reset locks")

    locked_faces: list[FaceCandidate] = []
    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            bgr = np.asanyarray(color_frame.get_data())
            depth_m = depth_frame_to_m(depth_frame)
            black_mask = build_black_mask(bgr, args)
            intrinsics = color_frame.profile.as_video_stream_profile().intrinsics
            detected_faces, color_mask = build_face_candidates(
                bgr, depth_m, intrinsics, profiles, black_mask, args
            )
            locked_faces = update_locked_faces(locked_faces, detected_faces, args)
            output = render_output(bgr, locked_faces, profiles)
            cv2.imshow(window_name, output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                locked_faces.clear()
                print("locked faces cleared")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    return 0


# 사용자가 조정할 수 있는 카메라, 검정 마스크, 색상, depth, 기하 판정 옵션을 정의한다.
# 기본값은 현재 D435i와 검은 테이프 큐브 배치에서 바로 실행할 수 있는 값이다.
def build_settings() -> Settings:
    #카메라, 색상, 검은 테이프, depth, 크기 판정 옵션을 정의한다.
    #기본값은 현재 D435i와 검은 테이프 큐브 배치에 맞춰져 있다. 특히
    #``size_scale``과 ``size_offset_mm``은 색상별 값이 아니라 모든 색상에
    #동일하게 적용되는 전역 보정값이다.
    """고정 설정 객체를 반환한다.

    함수 이름은 기존 호출 구조와의 호환성을 위해 남겨 두었지만, 더 이상
    명령줄 인자를 읽거나 별도의 옵션 파서를 호출하지 않는다.
    """
    return Settings()

def main() -> int:
    #``build_fixed_color_profiles``는 외부 이미지나 파일명을 읽지 않고
    #미리 지정된 RGB/HSV 범위를 반환하고, 같은 프로필로 D435i의 실시간
    #RGB/depth 영상을 처리한다. 기준 프로필은 콘솔에 출력하지 않는다.
    args = build_settings()
    args.face_depth_erode = max(1, int(args.face_depth_erode))
    if args.face_depth_erode % 2 == 0:
        args.face_depth_erode += 1

    profiles = build_fixed_color_profiles()
    return run_realsense(args, profiles)

if __name__ == "__main__":
    raise SystemExit(main())
