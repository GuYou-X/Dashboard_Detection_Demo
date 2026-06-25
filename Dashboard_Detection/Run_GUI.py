#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
汽车仪表画面异常检测 —— 图形界面入口
运行，在 GUI 中选择摄像头或视频文件后点击开始即可。
"""

import os
import threading
import time
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from Detector import InstrumentDetector

class DetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("汽车仪表画面异常检测")
        self.root.geometry("420x200")
        self.root.resizable(False, False)

        self.detector = None
        self.det_thread = None
        self.after_id = None

        # ---- 视频源选择 ----
        self.source_var = tk.IntVar(value=1)  # 1=camera, 2=video
        tk.Label(root, text="选择视频源：").grid(row=0, column=0, padx=10, pady=5, sticky='w')
        tk.Radiobutton(root, text="摄像头", variable=self.source_var, value=1).grid(row=1, column=0, sticky='w')
        tk.Radiobutton(root, text="视频文件", variable=self.source_var, value=2).grid(row=2, column=0, sticky='w')

        # 文件路径选择
        self.file_path = tk.StringVar()
        self.file_btn = tk.Button(root, text="选择文件", command=self.choose_file, state='normal')
        self.file_btn.grid(row=2, column=1, padx=5)
        self.file_label = tk.Label(root, text="未选择文件", fg="gray")
        self.file_label.grid(row=2, column=2, padx=5)

        # ---- 控制按钮 ----
        self.start_btn = tk.Button(root, text="开始检测", command=self.start_detection, width=10)
        self.start_btn.grid(row=3, column=0, padx=10, pady=20)
        self.stop_btn = tk.Button(root, text="停止", command=self.stop_detection, width=10, state='disabled')
        self.stop_btn.grid(row=3, column=1, padx=10)

        # ---- 状态栏 ----
        self.status_label = tk.Label(root, text="就绪", fg="blue")
        self.status_label.grid(row=4, column=0, columnspan=3, pady=5)

        # 关闭窗口时的处理
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def choose_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv"), ("所有文件", "*.*")]
        )
        if path:
            self.file_path.set(path)
            self.file_label.config(text=os.path.basename(path), fg="black")
        else:
            self.file_label.config(text="未选择文件", fg="gray")

    def start_detection(self):
        if self.detector is not None:
            messagebox.showwarning("警告", "检测已在运行中")
            return

        source_type = 'camera' if self.source_var.get() == 1 else 'video'
        source_path = self.file_path.get() if source_type == 'video' else None

        if source_type == 'video' and (not source_path or not os.path.exists(source_path)):
            messagebox.showerror("错误", "请选择有效的视频文件")
            return

        try:
            self.detector = InstrumentDetector(source_type, source_path)
        except Exception as e:
            messagebox.showerror("初始化失败", str(e))
            return

        # 启动检测线程
        self.det_thread = threading.Thread(target=self.detector.detection_loop, daemon=True)
        self.det_thread.start()

        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')
        self.status_label.config(text="运行中...", fg="green")

        # 创建 OpenCV 显示窗口（使用检测器从配置加载的尺寸）
        proc_w = self.detector.proc_width
        proc_h = self.detector.proc_height
        cv2.namedWindow('Dashboard Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Dashboard Detection', proc_w, proc_h)
        self.update_display()

    def update_display(self):
        """定时刷新 OpenCV 窗口，同时响应GUI"""
        if self.detector is None:
            return

        # 处理OpenCV窗口事件（必须调用waitKey）
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            self.stop_detection()
            return

        # 获取最新画面
        with self.detector.lock:
            frame = self.detector.display_frame
            status = self.detector.display_status
            color_bgr = self.detector.display_color   # 这是 BGR 格式

        if frame is not None:
            cv2.imshow('Dashboard Detection', frame)
            # tkinter 的 fg 需要 RGB 格式，所以转换一下
            color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])  # BGR -> RGB
            self.status_label.config(
                text=f"运行中  |  Frame: {status}",
                fg="#{:02x}{:02x}{:02x}".format(*color_rgb)
            )

        # 检查线程是否已结束
        if self.det_thread is not None and not self.det_thread.is_alive():
            self.on_detection_finished()
            return

        # 继续下一次定时刷新
        self.after_id = self.root.after(30, self.update_display)

    def stop_detection(self):
        """用户点击停止按钮"""
        if self.detector is not None:
            self.detector.running = False

    def on_detection_finished(self):
        """检测线程结束后清理资源"""
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        if self.det_thread is not None:
            self.det_thread.join(timeout=2)

        # 关闭 OpenCV 窗口（视频释放已由检测线程处理）
        cv2.destroyAllWindows()

        # 恢复界面状态
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.status_label.config(text="已停止", fg="blue")

        if self.detector:
            messagebox.showinfo("完成", f"检测结束，报告已保存至：\n{self.detector.output_dir}")

        self.detector = None
        self.det_thread = None

    def on_closing(self):
        """点击窗口X关闭时强制停止并退出"""
        # 取消还在等待的定时刷新，防止窗口销毁后仍调用回调
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        if self.detector is not None:
            self.detector.running = False
            time.sleep(0.3)  # 给线程一点时间退出
        if self.det_thread is not None:
            self.det_thread.join(timeout=2)

        self.root.destroy()

# ==================== 主入口 ====================
if __name__ == "__main__":
    root = tk.Tk()
    app = DetectionApp(root)
    root.mainloop()