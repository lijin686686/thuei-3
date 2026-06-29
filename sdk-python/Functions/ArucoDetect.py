#!/usr/bin/python3
# coding=utf8
import argparse
import os
import sys
import time

import cv2
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if SDK_DIR not in sys.path:
    sys.path.insert(0, SDK_DIR)

import browser_preview

DICTIONARIES = {
    'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
    'DICT_4X4_100': cv2.aruco.DICT_4X4_100,
    'DICT_4X4_250': cv2.aruco.DICT_4X4_250,
    'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
    'DICT_5X5_100': cv2.aruco.DICT_5X5_100,
    'DICT_5X5_250': cv2.aruco.DICT_5X5_250,
    'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
    'DICT_6X6_100': cv2.aruco.DICT_6X6_100,
    'DICT_6X6_250': cv2.aruco.DICT_6X6_250,
    'DICT_7X7_50': cv2.aruco.DICT_7X7_50,
    'DICT_7X7_100': cv2.aruco.DICT_7X7_100,
    'DICT_7X7_250': cv2.aruco.DICT_7X7_250,
}


def parse_camera(value):
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def create_detector(dictionary_name):
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARIES[dictionary_name])
    parameters = cv2.aruco.DetectorParameters()

    if hasattr(cv2.aruco, 'ArucoDetector'):
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)

        def detect(gray):
            return detector.detectMarkers(gray)

        return dictionary, detect

    def detect(gray):
        return cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)

    return dictionary, detect


def annotate_frame(frame, corners, ids):
    if ids is None or len(ids) == 0:
        cv2.putText(frame, 'No ArUco marker', (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
        return tuple()

    id_list = [int(marker_id) for marker_id in ids.flatten()]
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    for marker_corners, marker_id in zip(corners, id_list):
        points = marker_corners.reshape((4, 2)).astype(int)
        center_x = int(points[:, 0].mean())
        center_y = int(points[:, 1].mean())
        cv2.putText(frame, f'ID: {marker_id}', (center_x - 35, center_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    label = 'Detected IDs: ' + ', '.join(str(marker_id) for marker_id in id_list)
    cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)
    return tuple(id_list)


def maybe_print_ids(ids, state, interval):
    now = time.time()
    if not ids:
        return
    if ids != state['last_ids'] or now - state['last_time'] >= interval:
        print('Detected ArUco ID(s): ' + ', '.join(str(marker_id) for marker_id in ids))
        state['last_ids'] = ids
        state['last_time'] = now


def run_self_test(args):
    dictionary, detect = create_detector(args.dictionary)
    marker = cv2.aruco.generateImageMarker(dictionary, args.id, args.marker_size)
    marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    margin = max(40, args.marker_size // 4)
    canvas_size = args.marker_size + margin * 2
    canvas = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
    canvas[margin:margin + args.marker_size, margin:margin + args.marker_size] = marker_bgr

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detect(gray)
    detected_ids = annotate_frame(canvas, corners, ids)
    cv2.imwrite(args.output, canvas)

    if args.id in detected_ids:
        print(f'Self-test OK: detected ArUco ID {args.id}')
        print(f'Self-test image saved to {args.output}')
        return 0

    print(f'Self-test failed: expected ID {args.id}, got {detected_ids or "none"}')
    print(f'Self-test image saved to {args.output}')
    return 1


def run_camera(args):
    _, detect = create_detector(args.dictionary)
    camera = parse_camera(args.camera)
    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f'Cannot open camera: {args.camera}')
        return 1

    browser_preview.start()
    print(f'Using ArUco dictionary: {args.dictionary}')
    print('Put the ArUco marker in front of the camera. Press Ctrl+C to stop.')

    print_state = {'last_ids': tuple(), 'last_time': 0.0}
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Failed to read camera frame')
                time.sleep(0.2)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detect(gray)
            detected_ids = annotate_frame(frame, corners, ids)
            maybe_print_ids(detected_ids, print_state, args.print_interval)
            browser_preview.show(frame)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print('Stopping ArUco detector')
    finally:
        cap.release()
    return 0


def main():
    parser = argparse.ArgumentParser(description='Detect ArUco marker IDs from the camera.')
    parser.add_argument('--camera', default='0', help='camera index or video path, default: 0')
    parser.add_argument('--dictionary', default='DICT_6X6_250', choices=sorted(DICTIONARIES),
                        help='ArUco dictionary, default: DICT_6X6_250')
    parser.add_argument('--width', type=int, default=640, help='camera frame width')
    parser.add_argument('--height', type=int, default=480, help='camera frame height')
    parser.add_argument('--print-interval', type=float, default=1.0,
                        help='seconds between repeated terminal prints')
    parser.add_argument('--self-test', action='store_true', help='generate one marker image and detect it')
    parser.add_argument('--id', type=int, default=1, help='marker ID for --self-test')
    parser.add_argument('--marker-size', type=int, default=240, help='marker image size for --self-test')
    parser.add_argument('--output', default='/tmp/aruco_self_test.jpg', help='self-test output image')
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(args)
    return run_camera(args)


if __name__ == '__main__':
    sys.exit(main())
