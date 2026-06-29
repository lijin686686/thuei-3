#!/usr/bin/python3
# coding=utf8
import sys
from pathlib import Path
_SDK_DIR = next(path for path in Path(__file__).resolve().parents if (path / 'yaml_handle.py').exists())
if str(_SDK_DIR) not in sys.path:
    sys.path.insert(0, str(_SDK_DIR))
import math
import os
import threading

import yaml

import HiwonderSDK.Board as Board

def _load_motor_config():
    config_path = os.path.join(os.path.dirname(__file__), 'motor_config.yaml')
    default_dir = [1, 1, 1, 1]
    default_map = [1, 2, 3, 4]
    if not os.path.exists(config_path):
        return default_dir, default_map

    with open(config_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}

    wheel_init_dir = data.get('wheel_init_dir', default_dir)
    wheel_init_map = data.get('wheel_init_map', default_map)
    return wheel_init_dir, wheel_init_map


class MecanumChassis:
    # A = 67  # mm
    # B = 59  # mm
    # WHEEL_DIAMETER = 65  # mm

    def __init__(self, a=67, b=59, wheel_diameter=65, wheel_init_dir=None, wheel_init_map=None):
        if wheel_init_dir is None or wheel_init_map is None:
            config_dir, config_map = _load_motor_config()
            if wheel_init_dir is None:
                wheel_init_dir = config_dir
            if wheel_init_map is None:
                wheel_init_map = config_map

        self.a = a
        self.b = b
        self.wheel_diameter = wheel_diameter
        self.velocity = 0
        self.direction = 0
        self.angular_rate = 0
        Board.initMotors(motor_init_dir=wheel_init_dir, motor_init_map=wheel_init_map)

    def reset_motors(self):
        for i in range(1, 5):
            Board.setMotor(i, 0)
            
        self.velocity = 0
        self.direction = 0
        self.angular_rate = 0

    def set_velocity(self, velocity, direction, angular_rate, fake=False):
        """
        Use polar coordinates to control moving
        motor1 v1|  ↑  |v2 motor2
                 |     |
        motor3 v3|     |v4 motor4
        :param velocity: mm/s
        :param direction: Moving direction 0~360deg, 180deg<--- ↑ ---> 0deg
        :param angular_rate:  The speed at which the chassis rotates
        :param fake:
        :return:
        """
        rad_per_deg = math.pi / 180
        vx = velocity * math.cos(direction * rad_per_deg)
        vy = velocity * math.sin(direction * rad_per_deg)
        vp = -angular_rate * (self.a + self.b)
        v1 = int(vy + vx - vp) 
        v2 = int(vy - vx + vp)
        v3 = int(vy - vx - vp)
        v4 = int(vy + vx + vp)
        if fake:
            return
        Board.setMotor(1, v1) 
        Board.setMotor(2, v2)
        Board.setMotor(3, v3)
        Board.setMotor(4, v4)
        self.velocity = velocity
        self.direction = direction
        self.angular_rate = angular_rate

    def translation(self, velocity_x, velocity_y, fake=False):
        velocity = math.sqrt(velocity_x ** 2 + velocity_y ** 2)
        if velocity_x == 0:
            direction = 90 if velocity_y >= 0 else 270  # pi/2 90deg, (pi * 3) / 2  270deg
        else:
            if velocity_y == 0:
                direction = 0 if velocity_x > 0 else 180
            else:
                direction = math.atan(velocity_y / velocity_x)  # θ=arctan(y/x) (x!=0)
                direction = direction * 180 / math.pi
                if velocity_x < 0:
                    direction += 180
                else:
                    if velocity_y < 0:
                        direction += 360
        if fake:
            return velocity, direction
        else:
            return self.set_velocity(velocity, direction, 0)

