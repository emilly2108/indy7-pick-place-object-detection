import pyrealsense2 as rs
import numpy as np
import cv2

# 대표 색깔별 HSV 범위 사전 정의
COLOR_RANGES = {
    '빨강': {'lower': np.array([0, 100, 100]), 'upper': np.array([10, 255, 255])},
    '주황': {'lower': np.array([10, 100, 100]), 'upper': np.array([25, 255, 255])},
    '노랑': {'lower': np.array([25, 100, 100]), 'upper': np.array([35, 255, 255])},
    '초록': {'lower': np.array([35, 100, 50]), 'upper': np.array([85, 255, 255])},
    '파랑': {'lower': np.array([90, 100, 100]), 'upper': np.array([130, 255, 255])},
    '보라': {'lower': np.array([130, 100, 100]), 'upper': np.array([160, 255, 255])},
    '분홍': {'lower': np.array([160, 100, 100]), 'upper': np.array([179, 255, 255])},
    '흰색': {'lower': np.array([0, 0, 200]), 'upper': np.array([179, 30, 255])},  # 채도 낮고 명도 높음
    '검정': {'lower': np.array([0, 0, 0]), 'upper': np.array([179, 255, 50])},    # 명도 매우 낮음
}

def main():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    print("=== 색깔 검출 프로그램 ===")
    print("숫자 키로 검출할 색깔을 선택하세요:")
    print("1: 빨강, 2: 주황, 3: 노랑, 4: 초록, 5: 파랑")
    print("6: 보라, 7: 분홍, 8: 흰색, 9: 검정")
    print("'q': 종료")

    try:
        ctx = rs.context()
        if len(ctx.query_devices()) == 0:
            print("RealSense 카메라를 찾을 수 없습니다. USB 케이블과 전원을 확인하세요.")
            return

        pipeline.start(config)
    except RuntimeError as e:
        print(f"카메라를 시작할 수 없습니다: {e}")
        print("카메라가 연결되어 있는지, 드라이버가 정상인지 확인한 뒤 다시 실행하세요.")
        return

    # 초기 색깔 설정
    color_names = list(COLOR_RANGES.keys())
    current_color_idx = 0
    current_color = color_names[current_color_idx]

    cv2.namedWindow('Color Detection', cv2.WINDOW_NORMAL)

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(5000)
            except RuntimeError as e:
                print(f"프레임을 읽지 못했습니다: {e}")
                print("카메라 연결 상태를 확인한 뒤 다시 시도하세요.")
                break

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

            lower = COLOR_RANGES[current_color]['lower']
            upper = COLOR_RANGES[current_color]['upper']
            mask = cv2.inRange(hsv, lower, upper)

            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            result = cv2.bitwise_and(color_image, color_image, mask=mask)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                          cv2.CHAIN_APPROX_SIMPLE)

            detection_count = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 500:
                    detection_count += 1
                    x, y, w, h = cv2.boundingRect(contour)

                    box_color = (255, 255, 255) if current_color == '검정' else (0, 255, 0)
                    text_color = (255, 255, 255) if current_color == '검정' else (0, 255, 0)

                    cv2.rectangle(color_image, (x, y), (x+w, y+h), box_color, 3)

                    center_x = x + w // 2
                    center_y = y + h // 2
                    cv2.circle(color_image, (center_x, center_y), 5, (0, 0, 255), -1)

                    text = f'{current_color} #{detection_count}'
                    cv2.putText(color_image, text, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

            info_text = f'Detection: {current_color} | Count: {detection_count} | Press 1-9 to change color'
            cv2.putText(color_image, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(color_image, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            combined = np.hstack((color_image, mask_3ch, result))
            cv2.imshow('Color Detection', combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif ord('1') <= key <= ord('9'):
                idx = key - ord('1')
                if idx < len(color_names):
                    current_color = color_names[idx]
                    print(f"검출 색깔 변경: {current_color}")

    finally:
        try:
            pipeline.stop()
        except RuntimeError:
            pass
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()