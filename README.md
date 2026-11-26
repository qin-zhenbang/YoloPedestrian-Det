# YoloPedestrian-Det

基于 YOLOv8n 的行人检测性能评估（课程设计）。在 40 张 COCO val2017 图像、5 类场景上做纯 CPU 推理，统计检出 / 误检 / 漏检，并给出阈值权衡、CPU 耗时与失败案例。

**只做推理和评测，不训练；另附一个前后端连通的 Web 检测演示页。**

## 结果摘要

| 指标 | 数值 |
|---|---|
| 测试图 / 真值 | 40 张 / 703 人 |
| 检测框 | 264 |
| 检出 / 误检 / 漏检 | 249 / 15 / 454 |
| 检出率 | 35.4% |
| 精确率 | 94.3% |
| 单张 CPU 耗时 | 117.5 ms |

> 35.4% 是总体计数口径，受两张密集图影响很大：`night_007` + `crowd_005` 占真值 46%、漏检 67%；40 张逐图检出率中位数是 88.9%。

| 场景 | 图数 | 真值 | 检测 | 检出率 | 漏检率 |
|---|---:|---:|---:|---:|---:|
| day | 8 | 37 | 37 | 89.2% | 10.8% |
| night | 8 | 199 | 44 | 21.1% | 78.9% |
| occlusion | 8 | 38 | 46 | 100.0% | 0.0% |
| crowd | 8 | 376 | 113 | 30.1% | 69.9% |
| small | 8 | 53 | 24 | 43.4% | 56.6% |

## 快速开始

要求：Python 3.13（本项目在 3.13.14 上测试），CPU 即可，无需 GPU。

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python src/detector.py    # 冒烟：单图 / 批量 / 计时
python src/evaluate.py    # 生成三份 CSV
python src/visualize.py   # 生成图表、样图与失败案例
```

Linux / macOS 把激活命令换成 `source venv/bin/activate` 即可。

`weights/yolov8n.pt` 已随仓库提供，不需要另外下载。三个脚本有先后依赖：`visualize.py` 读取 `evaluate.py` 生成的 CSV，因此先跑 `evaluate.py`。

### Web 检测演示页

左右布局：左侧提交原图，右侧展示后端实时推理生成的带框结果图。前端只负责上传与展示，所有检测框、结果图和统计数字都由接口返回，不含离线模式、模拟数据或预置结果。

系统运行截图（提交 `day_005.jpg`、`conf=0.25`，后端返回 7 个检测框）：

![行人检测系统运行截图](web/screenshots/demo_success.png)

**技术选型**：前端为原生 HTML / CSS / JavaScript（ES Modules），无框架无构建；后端用 Flask 3.1 同时托管静态页面与 JSON 接口；推理复用 `src/detector.py`，画框复用 `src/visualize.py`。同源部署，无需 CORS 或额外静态服务器。

**启动**（项目根目录、虚拟环境）：

```powershell
venv\Scripts\python.exe web\server.py
# 浏览器打开 http://127.0.0.1:5000/，按 Ctrl+C 停止
```

首次启动会加载一次 `weights/yolov8n.pt`（约数秒）；依赖 `flask==3.1.3` 已写入 `requirements.txt`。

**接口**：

- `GET /api/health` → `{"code": 0, "status": "ok", "model": "weights/yolov8n.pt", "conf": 0.25, "device": "cpu"}`
- `POST /api/detect`：`multipart/form-data`，字段 `image`（JPG / PNG / WEBP，≤10 MB，长边 ≤4096 px）与可选 `conf`（0.05–0.90，缺省 0.25）。成功返回 `code=0`、`image_url`（后端即时绘制的带框 PNG data URL）、`boxes`（原图像素 xyxy + conf）、`count`、`width`、`height`。错误统一返回 JSON：400（缺文件 / 类型 / 解码 / conf 越界）、413（超过 10 MB）、500（推理异常）。

**页面状态**：服务未连接（徽标变红）、加载中（骨架 + 取消）、成功（带框图 + 统计条 + 下载）、空结果（0 框，提示降低 conf）、错误（中文原因 + 重试，保留原图）。另有文件预校验、60 秒超时、主动取消、迟到响应丢弃与 URL 释放。

**自检**：

```powershell
curl http://127.0.0.1:5000/api/health
curl -X POST http://127.0.0.1:5000/api/detect `
  -F "image=@data/samples/day/day_005.jpg" -F "conf=0.25"
curl -X POST http://127.0.0.1:5000/api/detect -F "conf=2.0"   # 错误分支
```

`day_005.jpg` 在 `conf=0.25` 应返回 7 个框（与 `docs/metrics_note.md` 逐图抽样一致），`conf=0.90` 返回 0 框，可据此确认推理真实生效。前端调 `conf` 只影响本次请求，不改写 `configs/exp.yaml` 或既有结果。

### 输出位置

- `results/tables/threshold_sweep.csv`：0.05–0.90 共 18 档阈值指标
- `results/tables/scene_breakdown.csv`：五场景检出 / 误检 / 漏检
- `results/tables/model_benchmark.csv`：本机 yolov8n 耗时 + 官方 yolov8s 参照
- `results/figures/`：四宫格、阈值双线图、耗时对比图、场景漏检柱状图
- `results/detection_samples/`：5 张场景样图 + 7 张失败案例

## 项目结构

```text
YoloPedestrian-Det/
├── README.md
├── requirements.txt
├── configs/
│   └── exp.yaml              # 全部实验参数（模型、阈值、场景、计时口径）
├── data/
│   ├── samples/              # 40 张测试图，按 day/night/occlusion/crowd/small 分组
│   ├── labels.csv            # 每张图的人工人数真值
│   └── SOURCES.md            # 图片来源与逐图 URL 登记
├── docs/
│   ├── metrics_note.md       # 指标口径、复核记录与引用注意
│   └── references.md         # 官方数据、COCO、YOLOv8 引用清单
├── results/
│   ├── figures/
│   ├── tables/
│   └── detection_samples/
├── src/
│   ├── detector.py           # 推理层：加载、单图 / 批量、计时
│   ├── evaluate.py           # 指标层：计数口径、阈值扫描、写 CSV
│   └── visualize.py          # 展示层：画框、四宫格、统计图
├── web/                      # 前后端检测演示页（原图 → 实时推理结果图）
│   ├── index.html            # 页面结构
│   ├── server.py             # Flask：静态托管 + /api/health + /api/detect
│   ├── css/                  # 令牌 / 布局 / 组件三份样式
│   ├── js/                   # 状态、上传、接口、渲染等六个模块
│   └── screenshots/          # 系统运行截图
└── weights/
    └── yolov8n.pt
```

## 实验设置

- **数据**：COCO val2017，40 张，5 场景各 8 张；图片与逐图来源见 [data/SOURCES.md](data/SOURCES.md)。
- **模型**：YOLOv8n COCO 预训练权重，`imgsz=640`，`classes=[0]`（只保留 person）。
- **基线阈值**：`conf=0.25`，NMS `iou=0.70`，全程 CPU。
- **计时**：预热 3 张，正式 20 张取均值；只统计 `preprocess + inference + postprocess`，`torch` 单线程，测完恢复原线程数。
- **参数来源**：全部读取 [configs/exp.yaml](configs/exp.yaml)，代码中不写死。

## 指标口径

真值只有每张图的人工总人数，没有逐人框，因此采用图像级计数口径：

- 检出 `TP = min(检测数, 真值)`
- 误检 `FP = max(检测数 - 真值, 0)`
- 漏检 `FN = max(真值 - 检测数, 0)`
- 检出率 `ΣTP / Σ真值`，精确率 `ΣTP / Σ检测数`

这意味着：

1. 同一人被重复检测会计入误检；
2. 框位置错误不影响检出 / 漏检，只要数量对得上就算检出；
3. 因此该指标**不能等同于 mAP**，适合课程场景下的快速横向比较。

更完整的口径、复核记录和报告引用注意事项见 [docs/metrics_note.md](docs/metrics_note.md)。

## 主要图表

![四宫格总览](results/figures/grid_overview.png)

![阈值对检出率与精确率的影响](results/figures/threshold_pr_curve.png)

其他图：

- [五场景漏检率](results/figures/scene_miss_rate.png)
- [CPU 耗时对比](results/figures/latency_compare.png)
- [失败案例目录](results/detection_samples)

## 数据与引用

- 数据集：COCO val2017（Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014）。
- 模型：Ultralytics YOLOv8，AGPL-3.0 / Enterprise 双许可。
- 图片：来自 Flickr，单张图片版权与许可见原页面；COCO 标注许可为 CC BY 4.0。
- 官方 yolov8s 128.4 ms 为 COCO val / 640 / CPU ONNX 口径，与本机 PyTorch 117.5 ms **不可直接比较**；官方同口径 yolov8n 为 80.4 ms。

完整引用格式、BibTeX 与核对结论见 [docs/references.md](docs/references.md)。

## 已知局限

- 40 张图是小样本，结果不代表 COCO 全量性能。
- `night_007`（约 160 人，±20）与 `crowd_005`（约 165 人，±10）为人工估算真值，对应场景漏检率有计数误差。
- CPU 耗时受机器负载影响，本项目曾观察到 110.8–146.9 ms 的波动。
- 计数口径不校验框位置，不能替代 mAP / AP 评估。

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/metrics_note.md](docs/metrics_note.md) | 指标定义、复核记录、引用注意 |
| [docs/references.md](docs/references.md) | 官方数据、COCO、YOLOv8 引用清单 |
| [data/SOURCES.md](data/SOURCES.md) | 40 张图片的逐图来源与 URL |
| [data/labels.csv](data/labels.csv) | 每张图的人工人数真值 |

## 说明

本项目仅用于课程设计与学习。代码未单独声明开源许可；第三方依赖、模型和数据的许可请遵循各自原始条款。
