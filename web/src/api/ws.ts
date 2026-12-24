import type { JobProgressEvent } from '../types/dijay';

export function buildWsUrl(wsPath: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${wsPath}`;
}

export function normalizeProgress(raw: number | undefined): number {
  if (typeof raw !== 'number' || Number.isNaN(raw)) return 0;
  return raw <= 1.0 && raw > 0 ? Math.round(raw * 100) : Math.round(raw);
}

export function watchJobWs(
  wsPath: string,
  onEvent: (event: JobProgressEvent) => void,
): Promise<JobProgressEvent | null> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(buildWsUrl(wsPath));
    let lastEvent: JobProgressEvent | null = null;
    let settled = false;

    ws.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(String(msg.data)) as JobProgressEvent;
        lastEvent = parsed;
        onEvent(parsed);
        if (parsed.status === 'failed' && !settled) {
          settled = true;
          ws.close();
          reject(new Error(parsed.error || parsed.message || 'Job failed'));
        } else if (parsed.status === 'completed' && !settled) {
          settled = true;
          ws.close();
          resolve(parsed);
        }
      } catch {
        // ignore non-JSON frames
      }
    };

    ws.onerror = () => {
      if (!settled) {
        settled = true;
        reject(new Error('WebSocket connection error'));
      }
    };

    ws.onclose = () => {
      if (!settled) {
        settled = true;
        if (lastEvent?.status === 'failed') {
          reject(new Error(lastEvent.error || lastEvent.message || 'Job failed'));
        } else {
          resolve(lastEvent);
        }
      }
    };
  });
}
