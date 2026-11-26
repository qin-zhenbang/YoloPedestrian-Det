const INITIAL = {
  phase: 'idle',
  service: 'checking',
  file: null,
  previewUrl: null,
  sourceName: '',
  conf: 0.25,
  taskId: 0,
  controller: null,
  resultUrl: null,
  stats: null,
  error: null,
};

export const state = { ...INITIAL };

const listeners = new Set();

export function setState(patch) {
  Object.assign(state, patch);
  listeners.forEach((fn) => fn(state));
}

export function subscribe(fn) {
  listeners.add(fn);
  fn(state);
  return () => listeners.delete(fn);
}

export function resetState() {
  if (state.previewUrl?.startsWith('blob:')) URL.revokeObjectURL(state.previewUrl);
  if (state.resultUrl?.startsWith('blob:')) URL.revokeObjectURL(state.resultUrl);
  Object.assign(state, INITIAL, {
    service: state.service,
    conf: state.conf,
    taskId: state.taskId + 1,
  });
  listeners.forEach((fn) => fn(state));
}

export function nextTaskId() {
  setState({ taskId: state.taskId + 1 });
  return state.taskId;
}
