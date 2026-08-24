"""큐브 윗면의 고정 색상 프로필과 색상 마스크를 처리한다."""

import cv2
import numpy as np

from cube_models import ColorProfile, Settings


# 실제로 사용하는 네 가지 색상만 유지한다. 주황색은 사용하지 않는다.
USE_COLORS = ("blue", "green", "yellow", "red")
EXPECTED_HSV = {
    "blue": ((96, 116),),
    "green": ((62, 90),),
    "yellow": ((18, 38),),
    "red": ((0, 14), (170, 179)),
}


def hue_distance(values: np.ndarray | int, center: int) -> np.ndarray:
    """HSV의 원형 Hue 공간에서 중심까지의 최단 거리를 계산한다."""
    diff = np.abs(np.asarray(values, dtype=np.int16) - int(center))
    return np.minimum(diff, 180 - diff)


def hue_in_ranges(
    hue_values: np.ndarray,
    ranges: tuple[tuple[int, int], ...],
    margin: int = 0,
) -> np.ndarray:
    """Hue 배열에서 지정한 범위에 들어오는 픽셀을 마스크로 반환한다."""
    result = np.zeros(hue_values.shape, dtype=bool)
    for low, high in ranges:
        low = (low - margin) % 180
        high = (high + margin) % 180
        if low <= high:
            result |= (hue_values >= low) & (hue_values <= high)
        else:
            result |= (hue_values >= low) | (hue_values <= high)
    return result


def expected_hue_center(color_name: str) -> tuple[int, int]:
    """색상별 사전 Hue 범위에서 중심값과 반폭을 반환한다."""
    ranges = EXPECTED_HSV[color_name]
    if color_name == "red":
        return 5, 9
    low, high = ranges[0]
    return (low + high) // 2, max(1, (high - low) // 2)


def rgb_to_ratio(rgb: np.ndarray) -> np.ndarray:
    """조명 세기 변화에 덜 민감하도록 RGB 합을 기준으로 정규화한다."""
    values = rgb.astype(np.float32)
    total = np.maximum(values.sum(axis=-1, keepdims=True), 1.0)
    return values / total * 255.0


def build_fixed_color_profiles() -> list[ColorProfile]:
    """저장된 기준값으로 파란색, 초록색, 노란색, 빨간색 프로필을 만든다."""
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


def build_color_mask(
    bgr: np.ndarray,
    profiles: list[ColorProfile],
    args: Settings,
) -> tuple[np.ndarray, np.ndarray]:
    """고정 프로필과 가장 가까운 색상만 남긴 마스크와 label map을 만든다."""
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


def color_name_for_component(
    component_mask: np.ndarray,
    label_map: np.ndarray,
    profiles: list[ColorProfile],
) -> str:
    """면 내부에서 가장 많이 나온 색상 label을 색상 이름으로 변환한다."""
    labels = label_map[component_mask > 0]
    labels = labels[labels > 0]
    if len(labels) == 0:
        return "unknown"
    value, count = np.unique(labels, return_counts=True)
    index = int(value[np.argmax(count)]) - 1
    return profiles[index].name if 0 <= index < len(profiles) else "unknown"
