# Dashboard-Detection（汽车仪表画面异常检测）

基于 OpenCV 的汽车仪表画面实时异常检测工具，支持摄像头或离线视频输入，可检测黑屏、噪声、撕裂、偏色、画面卡顿等异常，并自动保存异常帧和前后视频切片。

## 功能

- **黑屏检测**：绝对黑屏、相对基准帧的半黑屏
- **噪声检测**：画面出现大量随机噪点
- **撕裂检测**：垂直方向画面撕裂
- **偏色检测**：RGB 通道整体偏色
- **卡顿检测**：基于光流的画面静止/冻结
- **健康帧扫描**：自动寻找稳定健康的基准帧
- **异常帧保存**：异常发生时保存当前帧图片
- **视频切片**：自动录制异常前后 N 帧的视频片段
- **CLI 与 GUI**：支持命令行和图形界面两种运行方式

## 文件说明

| 文件 | 说明 |
|------|------|
| `Detector.py` | 核心检测模块，包含图像处理、检测逻辑和报告生成 |
| `config.yaml` | 配置文件，所有参数均可在此调整 |
| `Run_CLI.py` | 命令行入口，支持摄像头或视频文件检测 |
| `Run_GUI.py` | 图形界面入口，使用 Tkinter 构建，双击运行 |

## 环境依赖

- Python 3.7+
- OpenCV-Python：`pip install opencv-python`
- NumPy：`pip install numpy`
- PyYAML：`pip install pyyaml`
- Tkinter（通常随 Python 安装）

一键安装：
```bash
pip install opencv-python numpy pyyaml
```

## 配置说明

所有检测阈值、输出路径、切片参数等均在 `config.yaml` 中定义，可根据实际场景调整。关键配置项：

- `process.width / height`：处理分辨率（默认 640×480）
- `reference_scan`：基准帧扫描策略（最大扫描帧数、稳定帧数等）
- `healthy_frame`：健康帧的亮度、纹理、偏色限制
- `blackout_abs / blackout_semi`：绝对黑屏和半黑屏参数
- `noise / tear / color_shift`：噪声、撕裂、偏色检测参数
- `optical_flow`：光流卡顿检测参数
- `clip`：切片前后帧数、编码格式
- `output`：输出目录结构

## 使用方法

### 1. 命令行（CLI）

```bash
# 使用摄像头（需有摄像头设备）
python Run_CLI.py

# 使用视频文件（--source 为 video）
python Run_CLI.py --source video --path "你的视频文件路径.mp4"
```

运行时按 `q` 键可随时停止检测。

### 2. 图形界面（GUI）

```bash
python Run_GUI.py
```

- 选择“摄像头”或“视频文件”
- 视频模式下点击“选择文件”指定视频
- 点击“开始检测”
- 检测过程中可点击“停止”提前结束

检测完成后会弹出消息框，提示报告保存路径。

## 输出结果

每次运行会在 `../Output/` 下生成以源名称和时间戳命名的文件夹，结构如下：

```
Output/
└── camera_20250301_120000_123456/   （或视频文件名_时间戳）
    ├── Anomaly/                     # 异常帧图片
    ├── Anomaly_Clips/               # 异常视频切片
    └── Detection_Report.txt         # 文本检测报告
```

报告包含总帧数、正常帧数、异常帧列表及最终结论（OK/NG）。

## 注意事项

- 请确保 `Detector.py`、`config.yaml` 与运行脚本在同一目录下。
- 若使用摄像头，需保证摄像头可用且未被其他程序占用。