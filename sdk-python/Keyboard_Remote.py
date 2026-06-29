#!/usr/bin/python3
# coding=utf8
import argparse
import select
import sys
from pathlib import Path
import termios
import time
import tty

_SDK_DIR = next(path for path in Path(__file__).resolve().parents if (path / 'yaml_handle.py').exists())
if str(_SDK_DIR) not in sys.path:
    sys.path.insert(0, str(_SDK_DIR))
from ArmIK.ArmMoveIK import ArmIK
import HiwonderSDK.Board as Board
import HiwonderSDK.mecanum as mecanum

ARM_HOME = [0.0, 8.0, 10.0]
ARM_LIMITS = {
    'x': (-18.0, 18.0),
    'y': (4.0, 20.0),
    'z': (0.0, 18.0),
}

GRIPPER_OPEN = 2000
GRIPPER_CLOSE = 1500
GRIPPER_TIME = 400
ARM_STEP = 1.0
ARM_MOVE_TIME = 500
DRIVE_TIMEOUT = 0.45
SERVO_STEP = 40
SERVO_LIMITS = {
    1: (900, 2200),
    3: (500, 2500),
    4: (500, 2500),
    5: (500, 2500),
    6: (500, 2500),
}
SERVO_HOME = {
    1: 1500,
    3: 515,
    4: 2170,
    5: 945,
    6: 1500,
}

HELP = r'''
Keyboard remote control

Chassis:
  w forward        s backward
  a left           d right
  q rotate left    e rotate right
  space stop       +/- speed up/down

Arm end-effector, 1 cm each keypress:
  i forward(+y)    k backward(-y)
  j left(-x)       l right(+x)
  u up(+z)         o down(-z)
  z open gripper   x close gripper
  c arm home       p print state

Direct servo mode:
  m toggle IK/servo mode
  3/4/5/6 select joint servo
  1 select gripper servo
  [ decrease pulse  ] increase pulse
  r reset selected servo to home pulse
  In servo mode, i/k controls servo3, j/l controls servo6, u/o controls servo5.

Other:
  h help           Ctrl+C quit

Safety:
  Put the car on a stand before testing wheels.
  Chassis motion auto-stops if no drive key is received for a short time.
'''


def clamp(value, low, high):
    return max(low, min(high, value))


class KeyboardRemote:
    def __init__(self, dry_run=False, speed=45, turn=0.35):
        self.dry_run = dry_run
        self.speed = speed
        self.turn = turn
        self.arm = ARM_HOME[:]
        self.last_drive_time = 0.0
        self.drive_active = False
        self.ak = None if dry_run else ArmIK()
        self.chassis = None if dry_run else mecanum.MecanumChassis()
        self.servo_mode = False
        self.selected_servo = 3
        self.servo_pulses = SERVO_HOME.copy()

    def log(self, message):
        print(message, flush=True)

    def set_chassis(self, velocity, direction, angular_rate):
        self.last_drive_time = time.time()
        self.drive_active = velocity != 0 or angular_rate != 0
        self.log(f'chassis velocity={velocity} direction={direction} angular_rate={angular_rate}')
        if not self.dry_run:
            self.chassis.set_velocity(velocity, direction, angular_rate)

    def stop_chassis(self):
        if self.drive_active:
            self.log('chassis stop')
        self.drive_active = False
        if not self.dry_run:
            self.chassis.set_velocity(0, 0, 0)

    def maybe_auto_stop(self):
        if self.drive_active and time.time() - self.last_drive_time > DRIVE_TIMEOUT:
            self.stop_chassis()

    def arm_home(self):
        self.arm = ARM_HOME[:]
        self.log(f'arm home {tuple(self.arm)}')
        if not self.dry_run:
            Board.setPWMServoPulse(1, GRIPPER_CLOSE, GRIPPER_TIME)
            result = self.ak.setPitchRangeMoving(tuple(self.arm), -90, -90, 0, 1000)
            if result is False:
                self.log('arm home failed: unreachable')

    def move_arm(self, dx=0.0, dy=0.0, dz=0.0):
        old = self.arm[:]
        self.arm[0] = clamp(self.arm[0] + dx, *ARM_LIMITS['x'])
        self.arm[1] = clamp(self.arm[1] + dy, *ARM_LIMITS['y'])
        self.arm[2] = clamp(self.arm[2] + dz, *ARM_LIMITS['z'])
        target = tuple(self.arm)
        self.log(f'arm move {target}')
        if self.dry_run:
            return
        result = self.ak.setPitchRangeMoving(target, -90, -90, 0, ARM_MOVE_TIME)
        if result is False:
            self.arm = old
            self.log(f'arm move failed: unreachable, restored {tuple(self.arm)}')

    def gripper(self, pulse, label):
        self.log(f'gripper {label}')
        self.servo_pulses[1] = pulse
        if not self.dry_run:
            Board.setPWMServoPulse(1, pulse, GRIPPER_TIME)

    def set_servo(self, servo_id, pulse, label='servo'):
        low, high = SERVO_LIMITS[servo_id]
        pulse = int(clamp(pulse, low, high))
        self.servo_pulses[servo_id] = pulse
        self.log(f'{label} servo{servo_id} pulse={pulse}')
        if not self.dry_run:
            Board.setPWMServoPulse(servo_id, pulse, ARM_MOVE_TIME)

    def adjust_selected_servo(self, delta):
        pulse = self.servo_pulses[self.selected_servo] + delta
        self.set_servo(self.selected_servo, pulse, 'adjust')

    def toggle_servo_mode(self):
        self.servo_mode = not self.servo_mode
        mode = 'servo direct' if self.servo_mode else 'IK coordinate'
        self.log(f'mode={mode}')

    def select_servo(self, servo_id):
        self.selected_servo = servo_id
        self.log(f'selected servo{servo_id} pulse={self.servo_pulses.get(servo_id)}')

    def print_state(self):
        mode = 'servo' if self.servo_mode else 'IK'
        self.log(f'speed={self.speed} turn={self.turn:.2f} arm={tuple(self.arm)} mode={mode} selected_servo={self.selected_servo} servo_pulses={self.servo_pulses} dry_run={self.dry_run}')

    def handle_key(self, key):
        if key == 'w':
            self.set_chassis(self.speed, 90, 0)
        elif key == 's':
            self.set_chassis(self.speed, 270, 0)
        elif key == 'a':
            self.set_chassis(self.speed, 180, 0)
        elif key == 'd':
            self.set_chassis(self.speed, 0, 0)
        elif key == 'q':
            self.set_chassis(0, 90, -self.turn)
        elif key == 'e':
            self.set_chassis(0, 90, self.turn)
        elif key == ' ':
            self.stop_chassis()
        elif key == '+':
            self.speed = min(100, self.speed + 5)
            self.log(f'speed={self.speed}')
        elif key == '-':
            self.speed = max(10, self.speed - 5)
            self.log(f'speed={self.speed}')
        elif key == 'm':
            self.toggle_servo_mode()
        elif key in ('1', '3', '4', '5', '6'):
            self.select_servo(int(key))
        elif key == '[':
            self.adjust_selected_servo(-SERVO_STEP)
        elif key == ']':
            self.adjust_selected_servo(SERVO_STEP)
        elif key == 'r':
            self.set_servo(self.selected_servo, SERVO_HOME[self.selected_servo], 'reset')
        elif key == 'i':
            if self.servo_mode:
                self.set_servo(3, self.servo_pulses[3] + SERVO_STEP, 'adjust')
            else:
                self.move_arm(dy=ARM_STEP)
        elif key == 'k':
            if self.servo_mode:
                self.set_servo(3, self.servo_pulses[3] - SERVO_STEP, 'adjust')
            else:
                self.move_arm(dy=-ARM_STEP)
        elif key == 'j':
            if self.servo_mode:
                self.set_servo(6, self.servo_pulses[6] - SERVO_STEP, 'adjust')
            else:
                self.move_arm(dx=-ARM_STEP)
        elif key == 'l':
            if self.servo_mode:
                self.set_servo(6, self.servo_pulses[6] + SERVO_STEP, 'adjust')
            else:
                self.move_arm(dx=ARM_STEP)
        elif key == 'u':
            if self.servo_mode:
                self.set_servo(5, self.servo_pulses[5] + SERVO_STEP, 'adjust')
            else:
                self.move_arm(dz=ARM_STEP)
        elif key == 'o':
            if self.servo_mode:
                self.set_servo(5, self.servo_pulses[5] - SERVO_STEP, 'adjust')
            else:
                self.move_arm(dz=-ARM_STEP)
        elif key == 'z':
            self.gripper(GRIPPER_OPEN, 'open')
        elif key == 'x':
            self.gripper(GRIPPER_CLOSE, 'close')
        elif key == 'c':
            self.arm_home()
        elif key == 'p':
            self.print_state()
        elif key == 'h':
            print(HELP)

    def shutdown(self):
        self.log('shutdown: stop chassis')
        try:
            self.stop_chassis()
        except Exception as e:
            self.log(f'chassis stop failed: {e}')


def run(remote):
    old_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        print(HELP)
        remote.arm_home()
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
            if ready:
                key = sys.stdin.read(1)
                if key == '\x03':
                    raise KeyboardInterrupt
                remote.handle_key(key)
            remote.maybe_auto_stop()
    except KeyboardInterrupt:
        print('\nCtrl+C received')
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        remote.shutdown()


def self_test():
    remote = KeyboardRemote(dry_run=True, speed=45, turn=0.35)
    for key in ['w', ' ', 'a', 'd', 'q', 'e', '+', '-', 'm', '3', ']', '[', 'r', 'i', 'k', 'j', 'l', 'u', 'o', 'z', 'x', 'c', 'p']:
        remote.handle_key(key)
    remote.shutdown()
    print('self-test OK')


def main():
    parser = argparse.ArgumentParser(description='Keyboard remote controller for chassis and arm')
    parser.add_argument('--dry-run', action='store_true', help='print actions without touching hardware')
    parser.add_argument('--self-test', action='store_true', help='run non-interactive dry-run checks and exit')
    parser.add_argument('--speed', type=int, default=45, help='chassis speed, 10..100')
    parser.add_argument('--turn', type=float, default=0.35, help='chassis angular rate')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    speed = clamp(args.speed, 10, 100)
    remote = KeyboardRemote(dry_run=args.dry_run, speed=speed, turn=args.turn)
    run(remote)


if __name__ == '__main__':
    main()
