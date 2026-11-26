const el = {};

function cache() {
  if (el.ready) return;
  const ids = [
    'dropZone', 'fileInput', 'inputError', 'previewMeta', 'sourceImage', 'sourcePlaceholder',
    'confInput', 'confValue', 'detectBtn', 'cancelBtn', 'clearBtn', 'resultImage',
    'resultPlaceholder', 'resultEmpty', 'resultSkeleton', 'resultError', 'resultErrorText',
    'retryBtn', 'stats', 'statCount', 'statConf', 'statSize', 'statModel', 'legend',
    'downloadBtn', 'resultCaption', 'statusText', 'serviceBadge',
  ];
  ids.forEach((id) => { el[id] = document.getElementById(id); });
  el.ready = true;
}

export function dom() {
  cache();
  return el;
}

export function render(state, handlers) {
  cache();
  const body = document.body;
  body.dataset.state = state.phase;

  // 服务状态徽标：只在 checking / ok / down 三态之间切换，不受页面状态影响。
  const badge = {
    checking: ['服务连接中', ''],
    ok: ['服务已连接', 'is-ok'],
    down: ['服务未连接', 'is-down'],
  }[state.service] || ['服务未连接', 'is-down'];
  el.serviceBadge.textContent = badge[0];
  el.serviceBadge.className = `chip chip--status ${badge[1]}`.trim();

  el.sourceImage.hidden = !state.previewUrl;
  if (state.previewUrl) el.sourceImage.src = state.previewUrl;
  el.sourcePlaceholder.hidden = Boolean(state.previewUrl);
  el.previewMeta.textContent = state.sourceName || '尚未选择图片';

  el.confValue.textContent = state.conf.toFixed(2);

  el.inputError.hidden = !state.error || state.phase !== 'idle';
  if (state.error) el.inputError.textContent = state.error.message;

  el.detectBtn.disabled = !state.previewUrl || state.phase === 'uploading';
  el.detectBtn.textContent = state.phase === 'uploading' ? '检测中…' : '开始检测';
  el.cancelBtn.hidden = state.phase !== 'uploading';
  el.confInput.disabled = state.phase === 'uploading';

  const success = state.phase === 'success';
  const emptyResult = success && Number(state.stats?.countText) === 0;

  el.resultImage.hidden = !success || emptyResult;
  if (success && !emptyResult && state.resultUrl) el.resultImage.src = state.resultUrl;
  el.resultPlaceholder.hidden = state.phase !== 'idle' && state.phase !== 'selected';
  el.resultEmpty.hidden = !emptyResult;
  el.resultSkeleton.hidden = state.phase !== 'uploading';

  const failed = state.phase === 'error';
  el.resultError.hidden = !failed;
  if (failed) el.resultErrorText.textContent = state.error?.message || '未知错误';
  el.retryBtn.hidden = !failed || state.error?.retryable === false;

  el.stats.hidden = !success;
  if (success && state.stats) {
    el.statCount.textContent = state.stats.countText;
    el.statConf.textContent = state.stats.confText;
    el.statSize.textContent = state.stats.sizeText;
    el.statModel.textContent = state.stats.modelText;
  }

  el.legend.hidden = !success;
  el.downloadBtn.hidden = !success || emptyResult || !state.resultUrl;
  if (success && !emptyResult && state.resultUrl) el.downloadBtn.href = state.resultUrl;
  el.resultCaption.textContent = success ? handlers.caption(state) : '';

  el.statusText.textContent = {
    idle: state.service === 'down' ? '服务未连接，请启动后端' : '就绪',
    selected: '原图已载入，可开始检测',
    uploading: '正在向后端提交并等待推理结果…',
    success: emptyResult ? '检测完成：未检出行人' : '检测完成，结果已返回',
    error: `失败：${state.error?.message || '未知错误'}`,
  }[state.phase] || '就绪';
}
