"""큐브 검출에서 여러 모듈이 공유하는 자료 구조를 정의한다."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ColorProfile:
    """한 색상의 고정 RGB, 비율 RGB, HSV 프로필."""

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
    """검출된 큐브 윗면과 그 측정 결과."""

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
    """검출 모듈이 공유하는 고정 임계값 모음.

    카메라 해상도, FPS, 최종 크기 후보는 변경 대상이 아니므로 이 객체에
    넣지 않고 각각 실제 사용하는 코드 위치에 직접 고정한다.
    """

    # 크기 보정과 허용 오차
    strict_size: bool = False
    size_tolerance_mm: float = 4.0
    size_scale: float = 5.0 / 6.0
    size_offset_mm: float = 25.0 / 3.0

    # 유효한 depth 거리 범위
    min_depth_m: float = 0.25
    max_depth_m: float = 1.5

    # 검은 테이프 마스크 조건
    black_sat_max: int = 110
    black_value_max: int = 75
    black_gray_max: int = 75
    black_open_iterations: int = 1
    black_close_iterations: int = 1
    black_dilate: int = 5
    border_width: int = 7

    # 색상 마스크 조건
    runtime_hue_margin: int = 3
    max_color_ratio_score: float = 5.5
    runtime_sat_min: int = 45
    runtime_sat_drop: int = 100
    runtime_value_min: int = 30
    runtime_value_drop: int = 50
    runtime_chroma_min: int = 25

    # 색상 면 후보 조건
    min_face_area: float = 100.0
    max_face_area_ratio: float = 0.16
    min_face_aspect: float = 0.35
    max_face_aspect: float = 2.8
    min_rect_fill: float = 0.62
    min_color_fill: float = 0.35

    # 검은 테이프 변 지지 조건
    min_edge_support: float = 0.28
    min_supported_edges: int = 3
    min_average_support: float = 0.24

    # 면 내부 depth 조건
    face_depth_erode: int = 5
    min_depth_samples: int = 8
    max_face_depth_mad_mm: float = 15.0
    vertex_depth_radius: int = 4

    # 윗면 기하 조건
    min_square_ratio: float = 0.55
    max_corner_cos: float = 0.58
    min_top_normal_z: float = 0.25
    min_top_score: float = 0.38
    top_group_px: float = 75.0

    # LOCK 조건
    lock_match_px: float = 90.0
    max_cubes: int = 8
