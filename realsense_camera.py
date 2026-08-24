"""Intel RealSense D435i 연결, 프레임 정렬, 실시간 실행 루프."""

import sys

import cv2
import numpy as np

from cube_detector import build_black_mask, build_face_candidates
from cube_display import render_output
from cube_models import ColorProfile, FaceCandidate, Settings
from cube_tracking import update_locked_faces


def start_pipeline(rs):
    """D435i를 고정된 640x480@30 컬러·depth 스트림으로 시작한다."""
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


def depth_frame_to_m(depth_frame) -> np.ndarray:
    """RealSense raw depth를 미터 단위 float 배열로 변환한다."""
    raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)
    try:
        units = float(depth_frame.get_units())
    except AttributeError:
        units = 0.001
    return raw * units


def run_realsense(args: Settings, profiles: list[ColorProfile]) -> int:
    """D435i에서 프레임을 받아 검출·LOCK·화면 표시를 반복한다."""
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
            detected_faces, _ = build_face_candidates(
                bgr, depth_m, intrinsics, profiles, black_mask, args
            )
            locked_faces = update_locked_faces(locked_faces, detected_faces, args)
            output = render_output(bgr, locked_faces, profiles, black_mask)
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
