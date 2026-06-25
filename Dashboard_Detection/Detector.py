#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
汽车仪表画面异常检测核心模块
所有可调参数通过 config.yaml 管理
"""

import cv2
import numpy as np
import os
import yaml
import threading
from datetime import datetime
from collections import deque

def load_config(config_path='config.yaml'):
    """加载 YAML 配置文件，若不存在或为空则直接报错退出"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if config is None:
        raise ValueError(f"配置文件为空: {config_path}")
    return config

# ==================== 工具函数 ====================
def resize_frame(frame, width, height):
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

def compute_histogram(img, mask=None):
    hists = []
    for i in range(3):
        h = cv2.calcHist([img], [i], mask, [256], [0, 256])
        cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
        hists.append(h)
    return tuple(hists)

# ==================== 检测类 ====================
class InstrumentDetector:
    def __init__(self, source_type='camera', source_path=None, config_path='config.yaml'):
        self.config = load_config(config_path)  # 加载配置
        cfg = self.config  # 便于引用

        self.source_type = source_type
        self.source_path = source_path

        # 打开视频源
        if source_type == 'camera':
            self.cap = cv2.VideoCapture(0)
        else:
            if not source_path or not os.path.exists(source_path):
                raise ValueError(f"视频文件不存在: {source_path}")
            self.cap = cv2.VideoCapture(source_path)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开视频源")

        # 帧率
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps > 60:
            print(f"[WARNING] 帧率获取失败({fps})，使用默认 30")
            fps = 30.0
        self.fps = fps
        print(f"[INFO] 视频帧率: {self.fps:.2f}")

        # 图像处理尺寸
        self.proc_width = cfg['process']['width']
        self.proc_height = cfg['process']['height']

        # ---------- 基准帧扫描 ----------
        MAX_SCAN = cfg['reference_scan']['max_scan_frames']
        STABLE_NEED = cfg['reference_scan']['stable_check_frames']
        STABLE_DIFF = cfg['reference_scan']['stability_diff_threshold']

        found_healthy = False
        scan_frame = None
        candidate_ref = None
        stable_count = 0

        for i in range(MAX_SCAN):
            ret, frame = self.cap.read()
            if not ret:
                break
            small = resize_frame(frame, self.proc_width, self.proc_height)

            if self._is_healthy_frame(small):
                if candidate_ref is None:
                    candidate_ref = small
                    stable_count = 1
                else:
                    gray_cur = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    gray_can = cv2.cvtColor(candidate_ref, cv2.COLOR_BGR2GRAY)
                    diff = cv2.absdiff(gray_cur, gray_can)
                    if np.mean(diff) < STABLE_DIFF:
                        stable_count += 1
                    else:
                        candidate_ref = small
                        stable_count = 1

                if stable_count >= STABLE_NEED:
                    self.ref_frame = candidate_ref
                    found_healthy = True
                    print(f"[INFO] 在第 {i+1} 帧找到健康且稳定的基准帧（已连续稳定{STABLE_NEED}帧）")
                    break
            else:
                candidate_ref = None
                stable_count = 0

            scan_frame = small

        if not found_healthy:
            print("[WARNING] 未找到稳定的健康基准帧，将使用扫描的最后1帧作为基准（可能存在误判风险，需要人工介入）")
            if scan_frame is None:
                raise RuntimeError("未能读取任何帧，无法初始化基准")
            self.ref_frame = scan_frame

        self._compute_ref_params()

        # 统计数据
        self.total_frames = 0
        self.normal_frames = 0
        self.anomaly_frames = 0
        self.anomaly_records = []

        # 创建输出目录
        if self.source_type == 'camera':
            source_name = 'camera'
        else:
            source_name = os.path.splitext(os.path.basename(self.source_path))[0]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_cfg = cfg['output']
        self.output_dir = os.path.join(out_cfg['base_dir'], out_cfg['sub_dir'], f'{source_name}_{ts}')
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, out_cfg['anomaly_dir']), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, out_cfg['clip_dir']), exist_ok=True)

        # 切片相关
        self.frame_buffer = deque(maxlen=cfg['clip']['before'])
        self.in_clip = False
        self.clip_writer = None
        self.clip_countdown = 0
        self.clip_start_frame = None
        self.clip_count = 0

        # 多线程共享变量
        self.running = True
        self.display_frame = None
        self.display_status = "OK"
        self.display_color = (0, 255, 0)
        self.lock = threading.Lock()
        self.last_anomaly_type = None

        # 光流卡顿检测状态
        self.prev_gray = None
        self.tracked_points = None
        self.freeze_counter = 0
        self.freeze_triggered = False

        flow_cfg = cfg['optical_flow']
        self.flow_motion_thresh = flow_cfg['motion_thresh']
        self.flow_static_ratio = flow_cfg['static_ratio']
        self.freeze_consec_frames = max(5, int(self.fps * flow_cfg['freeze_time_threshold']))

        print("[INFO] 初始化完成")

    # ---------- 健康帧判断 ----------
    def _is_healthy_frame(self, frame):
        hcfg = self.config['healthy_frame']
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        mean_val = np.mean(gray)
        if mean_val < hcfg['min_mean'] or mean_val > hcfg['max_mean']:
            return False

        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if lap_var < hcfg['min_lap_var']:
            return False

        b, g, r = cv2.mean(frame)[:3]
        if max(b, g, r) - min(b, g, r) > hcfg['max_color_dev']:
            return False

        return True

    def _compute_ref_params(self):
        self.ref_gray = cv2.cvtColor(self.ref_frame, cv2.COLOR_BGR2GRAY)
        self.ref_lap_var = cv2.Laplacian(self.ref_gray, cv2.CV_64F).var()
        sobely = cv2.Sobel(self.ref_gray, cv2.CV_64F, 0, 1)
        self.ref_sobely_mean = np.mean(np.abs(sobely))
        self.ref_hists = compute_histogram(self.ref_frame)
        self.ref_means = cv2.mean(self.ref_frame)[:3]

    # ==================== 黑屏检测 ====================
    def check_blackout(self, gray):
        # ----- 绝对黑屏 -----
        abs_cfg = self.config['blackout_abs']
        mean_val = np.mean(gray)
        max_val = np.max(gray)
        std_val = np.std(gray)
        bright_ratio = np.sum(gray > abs_cfg['bright_pixel_thresh']) / gray.size

        if (mean_val < abs_cfg['mean_thresh'] and 
            max_val < abs_cfg['max_val_thresh'] and 
            std_val < abs_cfg['std_thresh'] and 
            bright_ratio < abs_cfg['bright_ratio_thresh']):
            self.last_anomaly_type = "Content Anomaly"
            return True

        # ----- 相对基准的半黑屏检测 -----
        semi_cfg = self.config['blackout_semi']
        ref_mean = np.mean(self.ref_gray)
        ref_lap = self.ref_lap_var
        cur_lap = cv2.Laplacian(gray, cv2.CV_64F).var()

        if mean_val < ref_mean * semi_cfg['ref_bright_ratio'] and \
           cur_lap < ref_lap * semi_cfg['ref_lap_ratio']:

            _, thresh = cv2.threshold(gray, semi_cfg['thresh_val'], 255, cv2.THRESH_BINARY)
            ksize = semi_cfg['morph_kernel_size']
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
            black_area_ratio = 1.0 - (np.sum(cleaned > 0) / cleaned.size)

            if black_area_ratio > semi_cfg['area_thresh']:
                self.last_anomaly_type = "Content Anomaly"
                return True

        return False

    def check_noise(self, gray):
        cfg = self.config['noise']
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if lap_var > self.ref_lap_var * cfg['lap_var_ratio'] and lap_var > cfg['lap_var_abs_thresh']:
            self.last_anomaly_type = "Content Anomaly"
            return True
        return False

    def check_tearing(self, gray):
        cfg = self.config['tear']
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        cur_mean = np.mean(np.abs(sobely))
        if cur_mean > self.ref_sobely_mean * cfg['sobel_y_ratio'] and cur_mean > cfg['sobel_y_abs_thresh']:
            self.last_anomaly_type = "Content Anomaly"
            return True
        return False

    def check_color_shift(self, frame):
        cfg = self.config['color_shift']
        hists = compute_histogram(frame)
        corrs = [cv2.compareHist(self.ref_hists[i], hists[i], cv2.HISTCMP_CORREL) for i in range(3)]
        if min(corrs) < cfg['hist_corr_thresh']:
            cur_means = cv2.mean(frame)[:3]
            devs = [abs(cur_means[i] - self.ref_means[i]) for i in range(3)]
            if all(d > cfg['mean_dev_thresh'] for d in devs):
                signs = [np.sign(cur_means[i] - self.ref_means[i]) for i in range(3)]
                if len(set(signs)) == 1:
                    return False
            self.last_anomaly_type = "Content Anomaly"
            return True
        return False

    def _update_optical_flow(self, gray):
        flow_cfg = self.config['optical_flow']
        if self.tracked_points is None or len(self.tracked_points) < 5:
            pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=flow_cfg['feature_count'],
                qualityLevel=flow_cfg['quality_level'],
                minDistance=flow_cfg['min_distance']
            )
            if pts is not None and len(pts) >= 3:
                self.tracked_points = pts.reshape(-1, 1, 2).astype(np.float32)
            else:
                self.tracked_points = None
            self.prev_gray = gray.copy()
            return

        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            return

        win_size = tuple(flow_cfg['win_size'])
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    flow_cfg['criteria'][0], flow_cfg['criteria'][1])

        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.tracked_points, None,
            winSize=win_size, maxLevel=flow_cfg['max_level'],
            criteria=criteria
        )

        if new_pts is None or len(new_pts) < 3:
            self.tracked_points = None
            self.prev_gray = gray.copy()
            return

        old = self.tracked_points.reshape(-1, 2)
        new = new_pts.reshape(-1, 2)
        displacements = np.linalg.norm(new - old, axis=1)

        static_ratio = np.sum(displacements < self.flow_motion_thresh) / len(displacements)

        if static_ratio >= self.flow_static_ratio:
            self.freeze_counter += 1
        else:
            self.freeze_counter = 0
            self.freeze_triggered = False

        self.tracked_points = new_pts[status.flatten() == 1].reshape(-1, 1, 2)
        self.prev_gray = gray.copy()

    def check_freeze(self, gray):
        flow_cfg = self.config['optical_flow']
        if self.freeze_counter >= self.freeze_consec_frames and not self.freeze_triggered:
            if self.prev_gray is not None:
                diff = np.abs(gray.astype(np.float32) - self.prev_gray.astype(np.float32))
                max_diff = np.max(diff)
                if max_diff > flow_cfg['max_diff_check']:
                    self.freeze_counter = 0
                    self.freeze_triggered = False
                    return False
                self.freeze_triggered = True
                self.last_anomaly_type = "Refresh Anomaly"
                return True
        return False

    def process_frame(self, frame, frame_idx):
        frame = resize_frame(frame, self.proc_width, self.proc_height)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        self._update_optical_flow(gray)

        if self.check_blackout(gray):
            self._save_anomaly(frame, frame_idx)
            return True
        if self.check_noise(gray):
            self._save_anomaly(frame, frame_idx)
            return True
        if self.check_tearing(gray):
            self._save_anomaly(frame, frame_idx)
            return True
        if self.check_color_shift(frame):
            self._save_anomaly(frame, frame_idx)
            return True
        if self.check_freeze(gray):
            self._save_anomaly(frame, frame_idx)
            return True

        return False

    def _save_anomaly(self, frame, frame_idx):
        anomaly_type = self.last_anomaly_type if self.last_anomaly_type else "Unknown"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fname = f"frame_{frame_idx:06d}_{ts}_{anomaly_type}.jpg"
        anomaly_dir = os.path.join(self.output_dir, self.config['output']['anomaly_dir'])
        path = os.path.join(anomaly_dir, fname)
        cv2.imwrite(path, frame)
        print(f"[异常] 帧号:{frame_idx:06d} 类型:{anomaly_type}")
        self.anomaly_records.append((frame_idx, anomaly_type, path))

    def _start_clip(self, frame, frame_idx):
        if self.in_clip:
            self.clip_writer.write(frame)
            self.clip_countdown = self.config['clip']['after']
            return
        anomaly_type = self.last_anomaly_type if self.last_anomaly_type else "Unknown"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        clip_cfg = self.config['clip']
        fname = f"clip_{frame_idx:06d}_{ts}_{anomaly_type}{clip_cfg['video_ext']}"
        clip_dir = os.path.join(self.output_dir, self.config['output']['clip_dir'])
        path = os.path.join(clip_dir, fname)
        fourcc = cv2.VideoWriter_fourcc(*clip_cfg['fourcc'])
        h, w = frame.shape[:2]
        self.clip_writer = cv2.VideoWriter(path, fourcc, self.fps, (w, h))
        self.clip_start_frame = frame_idx
        self.in_clip = True
        self.clip_countdown = clip_cfg['after']
        for buf in self.frame_buffer:
            self.clip_writer.write(buf)
        self.clip_writer.write(frame)
        self.clip_count += 1
        print(f"[切片] 开始录制，起始异常帧: {frame_idx} 类型:{anomaly_type}")

    def _end_clip(self):
        if self.in_clip and self.clip_writer:
            self.clip_writer.release()
            print(f"[切片] 录制完成")
            self.in_clip = False
            self.clip_writer = None

    def detection_loop(self):
        frame_idx = 1
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("[检测线程] 视频流结束")
                break

            self.frame_buffer.append(frame.copy())
            self.total_frames += 1
            frame_idx += 1

            is_ng = self.process_frame(frame, frame_idx)

            if is_ng:
                self.anomaly_frames += 1
                self._start_clip(frame, frame_idx)
                status = self.last_anomaly_type
                color = (0, 0, 255)
            else:
                self.normal_frames += 1
                if self.in_clip:
                    self.clip_writer.write(frame)
                    self.clip_countdown -= 1
                    if self.clip_countdown <= 0:
                        self._end_clip()
                status = "OK"
                color = (0, 255, 0)

            disp = resize_frame(frame, self.proc_width, self.proc_height)
            cv2.putText(disp, f"Frame: {frame_idx}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(disp, f"Status: {status}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            with self.lock:
                self.display_frame = disp
                self.display_status = status
                self.display_color = color

        if self.in_clip:
            self._end_clip()
        print("[检测线程] 退出")
        self.cap.release()
        self.generate_report()

    def generate_report(self):
        path = os.path.join(self.output_dir, 'Detection_Report.txt')
        conclusion = "OK" if self.anomaly_frames == 0 else "NG"
        with open(path, 'w', encoding='utf-8') as f:
            f.write("========== 仪表画面检测报告 ==========\n")
            f.write(f"源: {self.source_type}\n")
            if self.source_type == 'video':
                f.write(f"文件: {self.source_path}\n")
            f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总帧数: {self.total_frames}\n")
            f.write(f"正常: {self.normal_frames}\n")
            f.write(f"异常: {self.anomaly_frames}\n")
            f.write(f"切片: {self.clip_count}\n")
            f.write(f"结论: {conclusion}\n")
            f.write("------------------------------------\n")
            if self.anomaly_frames == 0:
                f.write("全程无异常。\n")
            else:
                f.write("异常帧列表:\n")
                for i, (fn, atype, p) in enumerate(self.anomaly_records, 1):
                    f.write(f"  {i}. 帧号:{fn:06d} 类型：{atype} 文件:{os.path.basename(p)}\n")
            f.write("====================================\n")
        print(f"[INFO] 报告已保存至: {path}")
        print(f"[结论] 总{self.total_frames}帧, 正常{self.normal_frames}, 异常{self.anomaly_frames} -> {conclusion}")