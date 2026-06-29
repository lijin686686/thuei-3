#!/usr/bin/python3
# coding=utf8
import argparse
import math
import os
import sys
import time
from dataclasses import dataclass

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

DEFAULT_CALIBRATION_PARAM = os.path.join(SDK_DIR, 'CameraCalibration', 'calibration_param.npz')


@dataclass
class MarkerPose:
    marker_id: int
    corners: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    tvec_cm: np.ndarray
    euler_deg: tuple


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


def load_camera_params(frame_shape, args):
    height, width = frame_shape[:2]
    if args.use_calibration:
        data = np.load(args.calibration_param)
        camera_matrix = data['mtx_array'].astype(np.float64)
        dist_coeffs = data['dist_array'].astype(np.float64)
        print(f'Using camera calibration: {args.calibration_param}')
        return camera_matrix, dist_coeffs

    focal = float(args.focal_px)
    camera_matrix = np.array([
        [focal, 0.0, width / 2.0],
        [0.0, focal, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    print(f'Using approximate camera matrix: focal={focal:.1f}px cx={width / 2.0:.1f} cy={height / 2.0:.1f}')
    return camera_matrix, dist_coeffs


def rotation_matrix_to_euler_deg(matrix):
    sy = math.sqrt(matrix[0, 0] * matrix[0, 0] + matrix[1, 0] * matrix[1, 0])
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(matrix[2, 1], matrix[2, 2])
        pitch = math.atan2(-matrix[2, 0], sy)
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    else:
        roll = math.atan2(-matrix[1, 2], matrix[1, 1])
        pitch = math.atan2(-matrix[2, 0], sy)
        yaw = 0.0
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


def estimate_marker_poses(corners, ids, camera_matrix, dist_coeffs, marker_size_m):
    if ids is None or len(ids) == 0:
        return []

    half = marker_size_m / 2.0
    object_points = np.array([
        [-half, half, 0.0],
        [half, half, 0.0],
        [half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)

    poses = []
    for marker_corners, marker_id in zip(corners, ids.flatten()):
        image_points = marker_corners.reshape((4, 2)).astype(np.float32)
        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not success:
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
            )
        if not success:
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        poses.append(MarkerPose(
            marker_id=int(marker_id),
            corners=image_points,
            rvec=rvec,
            tvec=tvec,
            tvec_cm=tvec.reshape(3) * 100.0,
            euler_deg=rotation_matrix_to_euler_deg(rotation),
        ))
    return poses


def choose_pose(poses, target_id):
    if not poses:
        return None
    if target_id is not None:
        for pose in poses:
            if pose.marker_id == target_id:
                return pose
        return None
    return sorted(poses, key=lambda pose: pose.tvec_cm[2])[0]


def draw_pose(frame, poses, selected_pose, camera_matrix, dist_coeffs, marker_size_m):
    if not poses:
        cv2.putText(frame, 'No ArUco marker', (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
        return

    for pose in poses:
        ids = np.array([[pose.marker_id]], dtype=np.int32)
        cv2.aruco.drawDetectedMarkers(frame, [pose.corners.reshape(1, 4, 2)], ids)
        axis_len = marker_size_m * 0.5
        cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, pose.rvec, pose.tvec, axis_len)

    if selected_pose is not None:
        x_cm, y_cm, z_cm = selected_pose.tvec_cm
        roll, pitch, yaw = selected_pose.euler_deg
        text = (f'ID {selected_pose.marker_id}  '
                f'x={x_cm:+.1f}cm y={y_cm:+.1f}cm z={z_cm:.1f}cm  '
                f'rpy={roll:+.0f},{pitch:+.0f},{yaw:+.0f}deg')
        cv2.putText(frame, text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 0), 2)


def format_pose(pose):
    x_cm, y_cm, z_cm = pose.tvec_cm
    roll, pitch, yaw = pose.euler_deg
    return (f'ID {pose.marker_id}: x={x_cm:+.1f}cm y={y_cm:+.1f}cm z={z_cm:.1f}cm '
            f'roll={roll:+.1f} pitch={pitch:+.1f} yaw={yaw:+.1f}')


TAUGHT_GRAB_SEQUENCE = [
    ('A/home', 1000, {1: 1020, 3: 500, 4: 2370, 5: 1700, 6: 1500}),
    ('B/above open', 1000, {1: 2200, 3: 500, 4: 1930, 5: 2100, 6: 1500}),
    ('C/grab open', 900, {1: 2200, 3: 860, 4: 1970, 5: 2460, 6: 1500}),
    ('D/grab close', 700, {1: 900, 3: 860, 4: 1970, 5: 2460, 6: 1500}),
    ('E/lift', 1000, {1: 1020, 3: 500, 4: 2370, 5: 1700, 6: 1500}),
]


class ArmGrabController:
    def __init__(self, args):
        self.args = args
        self.stable_frames = 0
        self.grab_done = False
        self.board = None

        if args.enable_motion:
            import HiwonderSDK.Board as Board
            self.board = Board
            print('Arm motion enabled: taught servo sequence will be sent to hardware')
        else:
            print('Arm motion disabled: add --enable-motion to actually move the arm')

    def stop(self):
        return None

    def update(self, pose):
        if pose is None:
            if self.stable_frames:
                print('target lost, stable counter reset')
            self.stable_frames = 0
            return False

        self.stable_frames += 1
        x_cm, y_cm, z_cm = pose.tvec_cm
        print(f'target visible frame {self.stable_frames}/{self.args.stable_frames}: '
              f'ID {pose.marker_id} x={x_cm:+.1f}cm y={y_cm:+.1f}cm z={z_cm:.1f}cm')
        return self.stable_frames >= self.args.stable_frames

    def set_servos(self, label, movetime, pulses):
        ordered = [1, 3, 4, 5, 6]
        print(f'taught pose {label}: ' + ' '.join(f'{servo}={pulses[servo]}' for servo in ordered))
        if not self.args.enable_motion:
            return
        data = [movetime, len(ordered)]
        for servo in ordered:
            data.extend([servo, int(pulses[servo])])
        self.board.setPWMServosPulse(data)
        time.sleep(movetime / 1000.0 + 0.25)

    def grab_sequence(self):
        if self.grab_done:
            return
        self.grab_done = True
        print('starting taught ArUco grab sequence')

        for label, movetime, pulses in TAUGHT_GRAB_SEQUENCE:
            self.set_servos(label, movetime, pulses)

        print('grab sequence finished')

def run_self_test(args):
    dictionary, detect = create_detector(args.dictionary)
    marker_size_px = 260
    marker = cv2.aruco.generateImageMarker(dictionary, args.id, marker_size_px)
    marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    margin = 100
    canvas = np.full((marker_size_px + margin * 2, marker_size_px + margin * 2, 3), 255, dtype=np.uint8)
    canvas[margin:margin + marker_size_px, margin:margin + marker_size_px] = marker_bgr

    camera_matrix = np.array([
        [args.focal_px, 0.0, canvas.shape[1] / 2.0],
        [0.0, args.focal_px, canvas.shape[0] / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detect(gray)
    poses = estimate_marker_poses(corners, ids, camera_matrix, dist_coeffs, args.marker_size_cm / 100.0)
    pose = choose_pose(poses, args.target_id)
    draw_pose(canvas, poses, pose, camera_matrix, dist_coeffs, args.marker_size_cm / 100.0)
    cv2.imwrite(args.output, canvas)

    if pose is None or pose.marker_id != args.id:
        print(f'Self-test failed: expected ID {args.id}')
        print(f'Self-test image saved to {args.output}')
        return 1

    print('Self-test OK: ' + format_pose(pose))
    print(f'Self-test image saved to {args.output}')
    return 0


def run_camera(args):
    _, detect = create_detector(args.dictionary)
    camera = parse_camera(args.camera)
    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f'Cannot open camera: {args.camera}')
        return 1

    ret, frame = cap.read()
    if not ret:
        print('Cannot read initial camera frame')
        cap.release()
        return 1

    camera_matrix, dist_coeffs = load_camera_params(frame.shape, args)
    marker_size_m = args.marker_size_cm / 100.0
    controller = ArmGrabController(args) if args.grab else None
    browser_preview.start()
    print(f'Using ArUco dictionary: {args.dictionary}')
    print(f'Marker size: {args.marker_size_cm:.1f}cm')
    print('Put the marker on the cube and place it in front of the camera. Press Ctrl+C to stop.')

    last_print_time = 0.0
    last_pose_text = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Failed to read camera frame')
                time.sleep(0.2)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detect(gray)
            poses = estimate_marker_poses(corners, ids, camera_matrix, dist_coeffs, marker_size_m)
            selected_pose = choose_pose(poses, args.target_id)
            draw_pose(frame, poses, selected_pose, camera_matrix, dist_coeffs, marker_size_m)

            now = time.time()
            if selected_pose is not None:
                pose_text = format_pose(selected_pose)
                if pose_text != last_pose_text or now - last_print_time >= args.print_interval:
                    print(pose_text)
                    last_pose_text = pose_text
                    last_print_time = now

            if controller is not None:
                target_ready = controller.update(selected_pose)
                if target_ready:
                    controller.grab_sequence()
                    if args.exit_after_grab:
                        break

            browser_preview.show(frame)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print('Stopping ArUco pose detector')
    finally:
        if controller is not None:
            controller.stop()
        cap.release()
    return 0


def main():
    parser = argparse.ArgumentParser(description='Estimate ArUco marker pose and optionally trigger a fixed arm grab.')
    parser.add_argument('--camera', default='0', help='camera index or video path, default: 0')
    parser.add_argument('--dictionary', default='DICT_6X6_250', choices=sorted(DICTIONARIES),
                        help='ArUco dictionary, default: DICT_6X6_250')
    parser.add_argument('--marker-size-cm', type=float, default=3.0,
                        help='printed marker side length in cm, default: 3.0')
    parser.add_argument('--target-id', type=int, default=None,
                        help='only track this marker ID; default tracks the nearest marker')
    parser.add_argument('--width', type=int, default=640, help='camera frame width')
    parser.add_argument('--height', type=int, default=480, help='camera frame height')
    parser.add_argument('--focal-px', type=float, default=650.0,
                        help='approximate focal length in pixels when not using calibration')
    parser.add_argument('--use-calibration', action='store_true',
                        help='load camera matrix/distortion from --calibration-param')
    parser.add_argument('--calibration-param', default=DEFAULT_CALIBRATION_PARAM,
                        help='npz with mtx_array and dist_array')
    parser.add_argument('--print-interval', type=float, default=0.6,
                        help='seconds between repeated terminal pose prints')

    parser.add_argument('--enable-motion', action='store_true',
                        help='actually send arm/gripper commands; omitted means dry-run')
    parser.add_argument('--stable-frames', type=int, default=8,
                        help='marker-visible frames required before grabbing')

    parser.add_argument('--grab', action='store_true',
                        help='run a fixed arm grab sequence after the marker is visible and stable')
    parser.add_argument('--keep-running-after-grab', dest='exit_after_grab', action='store_false',
                        help='keep detecting after one grab sequence')
    parser.set_defaults(exit_after_grab=True)
    parser.add_argument('--self-test', action='store_true', help='generate one marker image and estimate its pose')
    parser.add_argument('--id', type=int, default=12, help='marker ID for --self-test')
    parser.add_argument('--output', default='/tmp/aruco_pose_self_test.jpg', help='self-test output image')
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(args)
    return run_camera(args)


if __name__ == '__main__':
    sys.exit(main())
