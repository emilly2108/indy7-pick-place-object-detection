"""D435i 큐브 윗면 측정 프로그램의 모듈식 실행 시작점."""

from cube_colors import build_fixed_color_profiles
from cube_models import Settings
from realsense_camera import run_realsense


def main() -> int:
    """고정 설정과 색상 프로필을 준비한 뒤 RealSense 실행 루프를 시작한다."""
    args = Settings()

    # depth erosion 커널은 양수 홀수여야 하므로 시작 시 한 번만 보정한다.
    args.face_depth_erode = max(1, int(args.face_depth_erode))
    if args.face_depth_erode % 2 == 0:
        args.face_depth_erode += 1

    profiles = build_fixed_color_profiles()
    return run_realsense(args, profiles)


if __name__ == "__main__":
    raise SystemExit(main())
