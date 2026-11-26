"""行人检测 Web 服务：接收上传图片，调用项目推理层做真实检测，返回带框结果图与检测框数据。

复用 src/detector.py 的 load_config / load_model / detect_image 和 src/visualize.py 的 draw_boxes，
不复制推理逻辑、不返回任何预置结果。模型在服务启动时加载一次，之后每次请求真实推理。

启动：
    venv\\Scripts\\python.exe web/server.py
    （默认 http://127.0.0.1:5000）
"""

from __future__ import annotations

import base64
import io
import sys
import tempfile
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
CONFIG_PATH = PROJECT_ROOT / "configs" / "exp.yaml"

# src/ 下的脚本用同级导入（from detector import ...），把该目录加入模块搜索路径。
sys.path.insert(0, str(SRC_DIR))

from detector import detect_image, load_config, load_model  # noqa: E402
from visualize import draw_boxes  # noqa: E402

ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 4096

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

# 模型与配置在启动时加载一次；推理用锁串行化，避免 CPU 上并发争抢。
_state: dict = {"model": None, "cfg": None}
_lock = threading.Lock()


def _init_model() -> None:
    if _state["model"] is not None:
        return
    cfg = load_config(CONFIG_PATH)
    _state["cfg"] = cfg
    _state["model"] = load_model(cfg)


def _read_upload(file_storage) -> Image.Image:
    if file_storage is None or not file_storage.filename:
        raise ValueError("请求中没有图片文件（字段名应为 image）。")
    if file_storage.mimetype not in ALLOWED_MIME:
        raise ValueError(f"不支持的图片类型：{file_storage.mimetype or '未知'}，仅支持 JPG / PNG / WEBP。")

    raw = file_storage.read()
    if not raw:
        raise ValueError("上传的文件为空。")
    if len(raw) > MAX_BYTES:
        raise ValueError("图片超过 10 MB，请选择更小的文件。")

    try:
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("图片无法解码，请换一张图片重试。") from exc

    if max(image.size) > MAX_SIDE:
        raise ValueError(f"图片长边超过 {MAX_SIDE}px，请先缩小后重试。")
    return image


def _parse_conf(cfg: dict) -> float:
    raw = request.form.get("conf")
    if raw is None or raw == "":
        return float(cfg["model"]["conf"])
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError("conf 必须是 0.05–0.90 之间的数值。") from exc
    if not 0.05 <= value <= 0.90:
        raise ValueError("conf 必须在 0.05–0.90 范围内。")
    return value


def _detect(image: Image.Image, conf: float) -> tuple[str, list, tuple[int, int]]:
    """真实推理 → 画框 → 结果图转 data URL，返回 (结果图, 框列表, 原图尺寸)。"""
    with tempfile.TemporaryDirectory(prefix="yolo_web_") as tmp:
        source = Path(tmp) / "upload.jpg"
        image.save(source, "JPEG", quality=95)
        with _lock:
            detections = detect_image(_state["model"], source, _state["cfg"], conf)
        annotated = draw_boxes(str(source), detections)
        buffer = io.BytesIO()
        annotated.save(buffer, "PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    boxes = [
        {
            "x1": round(d.x1, 2), "y1": round(d.y1, 2),
            "x2": round(d.x2, 2), "y2": round(d.y2, 2),
            "conf": round(d.conf, 4),
        }
        for d in detections
    ]
    return f"data:image/png;base64,{encoded}", boxes, image.size


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename: str):
    # 只允许 web/ 下的静态资源，避免任意文件读取。
    target = (WEB_DIR / filename).resolve()
    if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
        return jsonify({"code": 403, "message": "禁止访问该路径"}), 403
    return send_from_directory(WEB_DIR, filename)


@app.route("/api/health", methods=["GET"])
def health():
    _init_model()
    return jsonify({
        "code": 0,
        "status": "ok",
        "model": str(_state["cfg"]["model"]["weights"]),
        "conf": float(_state["cfg"]["model"]["conf"]),
        "device": str(_state["cfg"]["model"]["device"]),
    })


@app.route("/api/detect", methods=["POST"])
def detect():
    try:
        _init_model()
        image = _read_upload(request.files.get("image"))
        conf = _parse_conf(_state["cfg"])
        result_url, boxes, size = _detect(image, conf)
        return jsonify({
            "code": 0,
            "image_url": result_url,
            "boxes": boxes,
            "count": len(boxes),
            "conf": conf,
            "width": size[0],
            "height": size[1],
        })
    except ValueError as exc:
        return jsonify({"code": 400, "message": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001 - 对外统一不暴露堆栈
        app.logger.exception("检测失败")
        return jsonify({"code": 500, "message": f"检测过程出错：{exc.__class__.__name__}，请稍后重试。"}), 500


@app.errorhandler(413)
def too_large(_exc):
    return jsonify({"code": 413, "message": "图片超过 10 MB，请选择更小的文件。"}), 413


@app.errorhandler(HTTPException)
def http_error(exc: HTTPException):
    return jsonify({"code": exc.code, "message": exc.description}), exc.code


if __name__ == "__main__":
    _init_model()
    print("模型已加载，服务启动：http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
