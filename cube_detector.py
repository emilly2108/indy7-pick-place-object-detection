"""검은 테이프와 색상 면에서 큐브 윗면 후보를 검출한다."""

import math

import cv2
import numpy as np

from cube_colors import build_color_mask, color_name_for_component
from cube_geometry import (
    classify_size,
    contour_to_quad,
    face_depth,
    measure_quad_edges,
    polygon_mask,
    quad_corner_cos,
)
from cube_models import FaceCandidate, ColorProfile, Settings


def build_black_mask(bgr: np.ndarray, args: Settings) -> np.ndarray:
    """HSV와 Gray 조건으로 검은색 테이프 픽셀만 마스크로 추출한다."""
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


def refine_quad_from_color(
    base_quad: np.ndarray,
    color_mask: np.ndarray,
    args: Settings,
) -> np.ndarray | None:
    """검은 테이프 후보 내부의 색상 영역으로 사각형을 다시 계산한다."""
    base_mask = polygon_mask(color_mask.shape, base_quad)
    inside_color = cv2.bitwise_and(base_mask, color_mask)
    contours, _ = cv2.findContours(inside_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < args.min_face_area:
        return None
    return contour_to_quad(contour, args)


def black_hole_contours(black_mask: np.ndarray, args: Settings) -> list[np.ndarray]:
    """검은 테이프 사각형 내부의 색상 면 후보 contour를 찾는다."""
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


def edge_black_support(
    quad: np.ndarray,
    black_mask: np.ndarray,
    args: Settings,
) -> list[float]:
    """사각형 네 변 주변에 검은 테이프 픽셀이 충분한지 계산한다."""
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


def select_top_faces(candidates: list[FaceCandidate], args: Settings) -> list[FaceCandidate]:
    """겹쳐 검출된 후보를 묶고 윗면 점수가 가장 높은 후보만 선택한다."""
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


def build_face_candidates(
    bgr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics,
    profiles: list[ColorProfile],
    black_mask: np.ndarray,
    args: Settings,
) -> tuple[list[FaceCandidate], np.ndarray]:
    """검은 테이프, 색상, depth, 사각형 조건을 순서대로 적용해 후보를 만든다."""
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
