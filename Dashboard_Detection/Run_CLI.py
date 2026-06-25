#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
汽车仪表画面异常检测 —— 命令行入口

# 摄像头
cd Dashboard_Detection
& C:\python\python.exe c:/Users/admin/Desktop/工作/Project/QTSS/Dashboard_Detection_Demo/Dashboard_Detection/Run_CLI.py

# 视频
cd Dashboard_Detection
python Run_CLI.py --source video --path C:/Users/admin/Desktop/工作/Project/QTSS/Dashboard_Detection_Demo/Video/Test-Video-001.mp4
"""

import argparse
import threading
import cv2
from Detector import InstrumentDetector

def display_loop(detector):
    """主线程显示循环：刷新OpenCV窗口并监听键盘"""
    cv2.namedWindow('Dashboard Detection', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Dashboard Detection', detector.proc_width, detector.proc_height)

    while detector.running:
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            detector.running = False
            break

        with detector.lock:
            frame_to_show = detector.display_frame
        if frame_to_show is not None:
            cv2.imshow('Dashboard Detection', frame_to_show)

    cv2.destroyAllWindows()

def run(source_type, source_path):
    det = InstrumentDetector(source_type, source_path)
    print("[INFO] 开始检测，按 'q' 退出")

    # 启动检测线程
    det_thread = threading.Thread(target=det.detection_loop, name="DetThread")
    det_thread.start()

    # 主线程进入显示循环
    display_loop(det)

    # 等待检测线程结束
    det_thread.join(timeout=5)
    print("[INFO] 程序结束")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='camera', help="视频源类型: camera 或 video")
    parser.add_argument('--path', default=None, help="视频文件路径（source=video时使用）")
    args = parser.parse_args()

    if args.source == 'video' and args.path is None:
        print("错误: 请用 --path 指定视频文件")
        exit(1)

    try:
        run(args.source, args.path)
    except Exception as e:
        print(f"运行出错: {e}")
        exit(1)