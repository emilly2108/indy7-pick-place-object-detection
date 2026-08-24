"""검출 결과를 OpenCV 화면에 그리는 표시 전용 모듈."""

import cv2
import numpy as np

from cube_geometry import horizontal_black_edge_intersections
from cube_models import ColorProfile, FaceCandidate


def draw_label(
    image: np.ndarray,
    text: str,
    xy: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    """영상 위에 화면 밖으로 잘리지 않는 검은 배경 라벨을 그린다."""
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


def render_output(
    bgr: np.ndarray,
    candidates: list[FaceCandidate],
    profiles: list[ColorProfile],
    black_mask: np.ndarray,
) -> np.ndarray:
    """원본 영상 위에 검출 결과와 수평 외곽 교점을 표시한다."""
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

        # 대각선 교점을 지나는 수평선이 검은 테이프 외곽과 만나는 두 점을 표시한다.
        section = horizontal_black_edge_intersections(candidate.quad, black_mask)
        if section is not None:
            _, left_point, right_point = section
            cv2.line(output, left_point, right_point, (255, 255, 255), 1, cv2.LINE_AA)
            for point in (left_point, right_point):
                cv2.circle(output, point, 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(output, point, 4, (0, 0, 255), -1, cv2.LINE_AA)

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
