"""큐브 윗면의 사각형, depth, 3D 변 길이를 계산한다."""

import math

import cv2
import numpy as np

from cube_models import Settings


def order_quad_points(points: np.ndarray) -> np.ndarray:
    """네 꼭짓점을 시계 방향에 가까운 순서로 정렬한다."""
    pts = points.reshape(-1, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    start = np.argmin(ordered[:, 0] + ordered[:, 1])
    ordered = np.roll(ordered, -start, axis=0)
    return ordered.astype(np.int32)


def polygon_mask(shape: tuple[int, int], quad: np.ndarray) -> np.ndarray:
    """사각형 내부를 255로 채운 이진 마스크를 만든다."""
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    return mask


def diagonal_intersection(quad: np.ndarray) -> np.ndarray:
    """사각형 두 대각선의 교점을 계산한다."""
    first = quad[0].astype(np.float32)
    opposite = quad[2].astype(np.float32)
    second = quad[1].astype(np.float32)
    other_opposite = quad[3].astype(np.float32)
    direction_a = opposite - first
    direction_b = other_opposite - second
    denominator = float(direction_a[0] * direction_b[1] - direction_a[1] * direction_b[0])
    if abs(denominator) < 1e-6:
        return quad.astype(np.float32).mean(axis=0)
    offset = second - first
    parameter = float((offset[0] * direction_b[1] - offset[1] * direction_b[0]) / denominator)
    return first + parameter * direction_a


def _horizontal_quad_intersections(quad: np.ndarray, y: float) -> tuple[float, float] | None:
    """지정한 y 좌표의 수평선과 사각형 변의 x 교점을 계산한다."""
    intersections: list[float] = []
    for index in range(4):
        p1 = quad[index].astype(np.float32)
        p2 = quad[(index + 1) % 4].astype(np.float32)
        dy = float(p2[1] - p1[1])
        if abs(dy) < 1e-6:
            continue
        if y < min(float(p1[1]), float(p2[1])) - 1e-6 or y > max(float(p1[1]), float(p2[1])) + 1e-6:
            continue
        ratio = (y - float(p1[1])) / dy
        if -1e-6 <= ratio <= 1.0 + 1e-6:
            intersections.append(float(p1[0] + ratio * (p2[0] - p1[0])))

    unique: list[float] = []
    for value in sorted(intersections):
        if not unique or abs(value - unique[-1]) > 1.0:
            unique.append(value)
    if len(unique) < 2:
        return None
    return unique[0], unique[-1]


def horizontal_black_edge_intersections(
    quad: np.ndarray,
    black_mask: np.ndarray,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    """대각선 교점을 지나는 수평선과 검은 테이프 외곽의 양 끝점을 찾는다.

    사각형 내부 변의 예상 x 위치 주변에서 검은 마스크를 검색하고, 왼쪽은
    가장 바깥쪽 픽셀을, 오른쪽은 가장 바깥쪽 픽셀을 선택한다. 얇거나 끊긴
    테이프도 놓치지 않도록 교점 주변의 짧은 y 방향 띠를 함께 검사한다.
    """
    center = diagonal_intersection(quad)
    inner_xs = _horizontal_quad_intersections(quad, float(center[1]))
    if inner_xs is None:
        return None

    edge_lengths = [
        float(np.linalg.norm(quad[(index + 1) % 4].astype(np.float32) - quad[index].astype(np.float32)))
        for index in range(4)
    ]
    edge_scale = max(1.0, float(np.median(edge_lengths)))
    search_radius = max(10, int(round(edge_scale * 0.30)))
    band_radius = max(1, min(5, int(round(edge_scale * 0.04))))
    height, width = black_mask.shape[:2]
    y = int(round(float(center[1])))
    y0 = max(0, y - band_radius)
    y1 = min(height, y + band_radius + 1)
    if y0 >= y1:
        return None
    black_columns = np.any(black_mask[y0:y1] > 0, axis=0)
    center_x = float(center[0])

    left_x = int(round(inner_xs[0]))
    left_start = max(0, left_x - search_radius)
    left_end = min(width - 1, left_x + search_radius)
    left_candidates = np.flatnonzero(black_columns[left_start : left_end + 1]) + left_start
    left_candidates = left_candidates[left_candidates < center_x]

    right_x = int(round(inner_xs[1]))
    right_start = max(0, right_x - search_radius)
    right_end = min(width - 1, right_x + search_radius)
    right_candidates = np.flatnonzero(black_columns[right_start : right_end + 1]) + right_start
    right_candidates = right_candidates[right_candidates > center_x]

    if len(left_candidates) == 0 or len(right_candidates) == 0:
        return None

    left_point = (int(left_candidates.min()), y)
    right_point = (int(right_candidates.max()), y)
    center_point = (int(round(float(center[0]))), y)
    return center_point, left_point, right_point


def contour_to_quad(contour: np.ndarray, args: Settings) -> np.ndarray | None:
    """contour를 측정에 사용할 네 꼭짓점 사각형으로 근사한다."""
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


def edge_lengths_px(quad: np.ndarray) -> list[float]:
    """사각형의 네 변 길이를 픽셀 단위로 계산한다."""
    return [
        math.dist(tuple(quad[index]), tuple(quad[(index + 1) % 4]))
        for index in range(4)
    ]


def quad_corner_cos(quad: np.ndarray) -> float:
    """네 꼭짓점의 직각성에서 가장 큰 절댓값 cosine을 계산한다."""
    values = []
    for index in range(4):
        previous = quad[(index - 1) % 4].astype(np.float32) - quad[index]
        following = quad[(index + 1) % 4].astype(np.float32) - quad[index]
        denominator = np.linalg.norm(previous) * np.linalg.norm(following)
        if denominator > 0:
            values.append(abs(float(np.dot(previous, following) / denominator)))
    return max(values) if values else 1.0


def valid_depth(depth_m: np.ndarray, args: Settings) -> np.ndarray:
    """설정한 최소·최대 거리 안의 유효한 depth 픽셀만 선택한다."""
    return (
        np.isfinite(depth_m)
        & (depth_m >= args.min_depth_m)
        & (depth_m <= args.max_depth_m)
    )


def face_depth(
    depth_m: np.ndarray,
    face_mask: np.ndarray,
    args: Settings,
) -> tuple[float | None, float | None]:
    """면 내부 depth의 중앙값과 MAD 오차를 계산한다."""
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


def sample_depth(
    depth_m: np.ndarray,
    point: np.ndarray,
    allowed_mask: np.ndarray,
    args: Settings,
) -> float | None:
    """꼭짓점 주변에서 유효한 depth 중앙값을 샘플링한다."""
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


def deproject(u: float, v: float, depth_m: float, intrinsics) -> np.ndarray:
    """컬러 영상 좌표와 depth를 RealSense 카메라 3D 좌표로 변환한다."""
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
    """사각형 네 변의 픽셀 길이와 3D 실측 길이를 계산한다."""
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


def classify_size(size_mm: float, sizes_mm: tuple[float, ...]) -> tuple[float, float]:
    """측정 길이를 가장 가까운 기준 크기와 오차로 변환한다."""
    nearest = min(sizes_mm, key=lambda size: abs(size - size_mm))
    return nearest, abs(nearest - size_mm)
