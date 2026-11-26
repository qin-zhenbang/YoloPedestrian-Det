import { state, setState, subscribe, resetState, nextTaskId } from './state.js';
import { checkHealth, detect } from './api.js';
import { validateFile, makePreview, bindDropZone } from './upload.js';
import { loadResult, statsFromPayload, captionFor } from './result.js';
import { dom, render } from './ui.js';

const el = dom();

function showError(message, phase = 'error') {
  setState({ phase, error: { message, retryable: true } });
}

function abortPending() {
  if (state.controller) {
    state.controller.abort();
    setState({ controller: null });
  }
}

async function chooseFile(file) {
  const problem = validateFile(file);
  if (problem) {
    showError(problem, 'idle');
    return;
  }

  abortPending();
  if (state.previewUrl?.startsWith('blob:')) URL.revokeObjectURL(state.previewUrl);

  try {
    const preview = await makePreview(file);
    setState({
      phase: 'selected',
      file,
      previewUrl: preview.url,
      sourceName: `${file.name} · ${preview.width}×${preview.height}`,
      resultUrl: null,
      stats: null,
      error: null,
    });
  } catch (error) {
    showError(error.message, 'idle');
  }
}

async function runDetection() {
  if (!state.file) {
    showError('请先选择图片。', 'idle');
    return;
  }

  const taskId = nextTaskId();
  setState({ phase: 'uploading', error: null, resultUrl: null, stats: null });

  const controller = new AbortController();
  setState({ controller });

  try {
    const payload = await detect(state.file, state.conf, controller.signal);
    if (taskId !== state.taskId) return;

    const resultUrl = await loadResult(payload.image_url);
    if (taskId !== state.taskId) return;

    setState({
      phase: 'success',
      resultUrl,
      stats: statsFromPayload(payload),
      controller: null,
    });
  } catch (error) {
    if (taskId !== state.taskId) return;
    setState({ phase: 'error', error: { message: error.message, retryable: true }, controller: null });
  }
}

function clearAll() {
  abortPending();
  resetState();
  el.resultImage.removeAttribute('src');
  el.sourceImage.removeAttribute('src');
}

function bind() {
  bindDropZone(el.dropZone, el.fileInput, chooseFile);
  el.detectBtn.addEventListener('click', runDetection);
  el.cancelBtn.addEventListener('click', () => {
    abortPending();
    setState({ phase: 'selected', error: null });
  });
  el.clearBtn.addEventListener('click', clearAll);
  el.retryBtn.addEventListener('click', runDetection);
  el.confInput.addEventListener('input', () => {
    setState({ conf: Number(el.confInput.value) });
  });
}

async function init() {
  bind();
  subscribe((current) => render(current, { caption: captionFor }));

  try {
    await checkHealth();
    setState({ service: 'ok' });
  } catch {
    setState({ service: 'down' });
  }
}

init();
