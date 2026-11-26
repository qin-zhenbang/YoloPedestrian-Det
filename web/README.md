# Web 演示页面（真实前后端）

左右布局的检测演示页：左侧提交并预览原图，右侧展示**后端实时推理生成**的带标注框结果图。前端只负责上传与展示，所有检测框、结果图和统计数字都由后端接口返回，页面不含离线模式、模拟数据或写死的静态结果。

## 技术选型

| 层 | 实现 |
|---|---|
| 前端 | 原生 HTML / CSS / JavaScript（ES Modules），无框架、无构建步骤 |
| 后端 | Flask 3.1，同时托管静态页面与 JSON 接口 |
| 推理 | 复用 `src/detector.py` 的 `load_config` / `load_model` / `detect_image` |
| 画框 | 复用 `src/visualize.py` 的 `draw_boxes`，保证与仓库样图样式一致 |

同源部署，不需要配置 CORS，也不需要额外启动静态服务器。

## 运行截图

提交 `day_005.jpg`、`conf=0.25` 后的实际页面。左侧为上传的原图，右侧为后端实时推理并绘制标注框的结果图，下方统计条显示检测框数、阈值、原图尺寸与模型：

![系统运行截图](screenshots/demo_success.png)

## 启动

在项目根目录、使用项目虚拟环境：

```powershell
cd C:\code\python\YoloPedestrian-Det
venv\Scripts\python.exe web\server.py
```

服务默认监听 `http://127.0.0.1:5000`，启动时会加载一次 `weights/yolov8n.pt`（首次约数秒）。浏览器打开 <http://127.0.0.1:5000/> 即可。按 `Ctrl+C` 停止。

依赖已写入根目录 `requirements.txt`（`flask==3.1.3`）；若尚未安装：

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 接口

### `GET /api/health`

页面加载时调用，用于显示服务连接状态。

```json
{"code": 0, "status": "ok", "model": "weights/yolov8n.pt", "conf": 0.25, "device": "cpu"}
```

### `POST /api/detect`

请求 `multipart/form-data`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `image` | File | JPG / PNG / WEBP，≤10 MB，长边 ≤4096 px |
| `conf` | string | 可选，0.05–0.90；缺省用 `exp.yaml` 的 0.25 |

成功响应：

```json
{
  "code": 0,
  "image_url": "data:image/png;base64,...",
  "boxes": [{"x1": 425.72, "y1": 103.14, "x2": 499.87, "y2": 253.02, "conf": 0.8851}],
  "count": 7,
  "conf": 0.25,
  "width": 500,
  "height": 365
}
```

`boxes` 为原图像素 xyxy，与 `src/detector.py` 的 `Detection` 一致；`image_url` 是后端即时绘制的带框 PNG（data URL），不是仓库里的预置图。每次请求都会真实调用模型，`conf` 变化会改变返回框数。

错误统一返回 JSON：

| 情况 | HTTP | 响应示例 |
|---|---|---|
| 缺文件 | 400 | `{"code":400,"message":"请求中没有图片文件…"}` |
| 类型不符 / 解码失败 / 尺寸过大 | 400 | `{"code":400,"message":"不支持的图片类型…"}` |
| conf 越界 | 400 | `{"code":400,"message":"conf 必须在 0.05–0.90 范围内。"}` |
| 超过 10 MB | 413 | `{"code":413,"message":"图片超过 10 MB…"}` |
| 推理异常 | 500 | `{"code":500,"message":"检测过程出错…"}` |

推理用线程锁串行化，避免 CPU 上并发请求相互争抢；临时文件在请求结束时自动清理。

## 页面状态

| 状态 | 表现 |
|---|---|
| 服务未连接 | 顶栏徽标变红，状态条提示启动后端 |
| 加载中 | 按钮显示"检测中…"并禁用、出现取消按钮、结果区显示推理骨架 |
| 成功 | 显示带框结果图、检测框数 / 阈值 / 原图尺寸 / 模型，可下载结果图 |
| 空结果 | 提示"本次未检出行人，可尝试降低 conf"，属于成功态而非错误 |
| 错误 | 结果区显示后端返回的中文原因 + 重试按钮，左栏原图保留 |

前端另外覆盖：文件类型与大小预校验、图片解码校验、60 秒超时、主动取消、结果图预加载成功后再替换 DOM、`taskId` 丢弃迟到响应、`blob:` URL 释放。错误文案只给原因与下一步动作，不暴露堆栈。

## 自检

```powershell
# 服务状态
curl http://127.0.0.1:5000/api/health

# 真实推理（返回 count 与 boxes）
curl -X POST http://127.0.0.1:5000/api/detect `
  -F "image=@data/samples/day/day_005.jpg" -F "conf=0.25"

# 错误分支
curl -X POST http://127.0.0.1:5000/api/detect -F "conf=2.0"
```

用 `day_005.jpg` 在 `conf=0.25` 时应返回 7 个框，与 `docs/metrics_note.md` 的逐图抽样一致；把 conf 调到 0.90 会返回 0 个框，可据此确认推理真实生效。

## 文件结构

```text
web/
├── index.html              页面结构与语义分区
├── server.py               Flask 服务：静态托管 + /api/health + /api/detect
├── README.md               本文件
├── css/
│   ├── tokens.css          设计令牌与基础样式
│   ├── layout.css          左右栅格、顶栏、响应式断点
│   └── components.css      上传区、卡片、状态态、滑块
├── screenshots/
│   └── demo_success.png    系统运行截图
└── js/
    ├── main.js             入口、事件绑定、检测流程编排
    ├── state.js            单一状态源与订阅渲染
    ├── upload.js           选择 / 拖放 / 校验 / 图片预加载
    ├── api.js              健康检查、请求、超时、响应校验
    ├── result.js           结果图预加载与统计整理
    └── ui.js               状态到 DOM 的渲染
```

## 口径与边界

- 页面与仓库评测一致，采用**图像级计数口径**：`TP = min(检测数, 真值)`，不等同于 mAP，也不校验框位置。
- 前端可调节 `conf` 只影响本次请求，不改写 `configs/exp.yaml`，不影响 `results/tables/` 的既有结果。
- 上传的任意图片没有真值人数，因此页面不显示真值或检出率，只显示检测框数与原图信息。
- 当前仅支持单张图片、单类 `person`；未做批量、训练、部署，也不持久化上传的图片。
