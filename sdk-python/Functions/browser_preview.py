#!/usr/bin/python3
# coding=utf8
import os
import sys
import threading

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import MjpgServer

_started = False


def start():
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=MjpgServer.startMjpgServer, daemon=True).start()
    print('Browser preview: if using SSH port forwarding, open http://127.0.0.1:8080/ in your local browser')


def show(frame):
    MjpgServer.img_show = frame
