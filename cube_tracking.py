"""프레임 사이에서 검출된 큐브 윗면의 LOCK 상태를 관리한다."""

import math

import numpy as np

from cube_models import FaceCandidate, Settings


def update_locked_faces(
    locked_faces: list[FaceCandidate],
    detected_faces: list[FaceCandidate],
    args: Settings,
) -> list[FaceCandidate]:
    """현재 후보를 이전 LOCK 후보와 색상·위치로 연결한다."""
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
