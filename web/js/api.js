const DETECT_ENDPOINT = '/api/detect';
const HEALTH_ENDPOINT = '/api/health';
const TIMEOUT_MS = 60000;

function abortWithTimeout(controller) {
  return setTimeout(() => controller.abort(), TIMEOUT_MS);
}

export async function checkHealth() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(HEALTH_ENDPOINT, { signal: controller.signal });
    if (!response.ok) throw new Error(`服务返回 ${response.status}`);
    const payload = await response.json();
    if (payload.code !== 0) throw new Error(payload.message || '服务状态异常');
    return payload;
  } finally {
    clearTimeout(timer);
  }
}

export async function detect(file, conf, externalSignal) {
  const controller = new AbortController();
  const timer = abortWithTimeout(controller);

  // 用户主动取消（externalSignal）与超时都统一转成同一个 abort。
  const relay = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) relay();
    else externalSignal.addEventListener('abort', relay, { once: true });
  }

  const body = new FormData();
  body.append('image', file);
  body.append('conf', String(conf));

  try {
    const response = await fetch(DETECT_ENDPOINT, {
      method: 'POST',
      body,
      signal: controller.signal,
    });

    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new Error('服务返回的不是有效 JSON，请检查后端是否正常启动。');
    }

    if (!response.ok) {
      throw new Error(payload?.message || `检测服务返回 ${response.status}`);
    }
    if (payload?.code !== 0) {
      throw new Error(payload?.message || '检测失败。');
    }
    validate(payload);
    return payload;
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new Error(externalSignal?.aborted
        ? '检测已取消。'
        : '检测超时（60 秒），请稍后重试或使用更小的图片。');
    }
    if (error instanceof TypeError) {
      throw new Error('无法连接检测服务，请确认后端已启动（python web/server.py）。');
    }
    throw error;
  } finally {
    clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener('abort', relay);
  }
}

function validate(payload) {
  if (!payload.image_url || typeof payload.image_url !== 'string') {
    throw new Error('检测结果缺少结果图。');
  }
  if (!Array.isArray(payload.boxes)) {
    throw new Error('检测结果缺少标注框数据。');
  }
  for (const box of payload.boxes) {
    const nums = [box.x1, box.y1, box.x2, box.y2, box.conf];
    if (!nums.every((n) => typeof n === 'number' && Number.isFinite(n))) {
      throw new Error('标注框数据包含非法数值。');
    }
  }
}
