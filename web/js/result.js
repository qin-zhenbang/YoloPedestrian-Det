import { preloadImage } from './upload.js';

export async function loadResult(url) {
  await preloadImage(url);
  return url;
}

export function statsFromPayload(payload) {
  return {
    countText: String(payload.count ?? payload.boxes?.length ?? 0),
    confText: String(payload.conf ?? '0.25'),
    sizeText: payload.width && payload.height ? `${payload.width}×${payload.height}` : '—',
    modelText: 'yolov8n',
  };
}

export function captionFor(state) {
  if (!state.sourceName) return '';
  return `${state.sourceName} · conf ${state.conf} · 检测 ${state.stats?.countText ?? 0} 框`;
}
