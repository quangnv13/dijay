import { useEffect, useRef, useState } from 'react';
import { buildWsUrl } from '../api/ws';
import type {
  AgentActivityState,
  ProjectEventMessage,
  ProjectSyncScope,
} from '../types/dijay';

export interface ProjectLiveSyncState {
  connected: boolean;
  activity: AgentActivityState | null;
  revision: number;
  scopeRevisions: Record<ProjectSyncScope, number>;
  lastScopes: ProjectSyncScope[];
  recentlyUpdatedTransition: number | null;
}

const INITIAL_SCOPES: Record<ProjectSyncScope, number> = {
  project: 0,
  plan: 0,
  previews: 0,
  samples: 0,
  export: 0,
};

export function useProjectLiveSync(
  projectName: string,
  enabled: boolean,
): ProjectLiveSyncState {
  const [connected, setConnected] = useState(false);
  const [activity, setActivity] = useState<AgentActivityState | null>(null);
  const [revision, setRevision] = useState(0);
  const [scopeRevisions, setScopeRevisions] =
    useState<Record<ProjectSyncScope, number>>(INITIAL_SCOPES);
  const [lastScopes, setLastScopes] = useState<ProjectSyncScope[]>([]);
  const [recentlyUpdatedTransition, setRecentlyUpdatedTransition] = useState<number | null>(
    null,
  );

  const clearActivityTimerRef = useRef<number | null>(null);
  const clearHighlightTimerRef = useRef<number | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);

  useEffect(() => {
    setConnected(false);
    setActivity(null);
    setLastScopes([]);
    setRecentlyUpdatedTransition(null);

    if (!enabled || !projectName) {
      return undefined;
    }

    let disposed = false;
    let ws: WebSocket | null = null;
    let attempt = 0;

    const clearTimers = () => {
      if (clearActivityTimerRef.current !== null) {
        window.clearTimeout(clearActivityTimerRef.current);
        clearActivityTimerRef.current = null;
      }
      if (clearHighlightTimerRef.current !== null) {
        window.clearTimeout(clearHighlightTimerRef.current);
        clearHighlightTimerRef.current = null;
      }
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
    };

    const scheduleActivityClear = (ms: number) => {
      if (clearActivityTimerRef.current !== null) {
        window.clearTimeout(clearActivityTimerRef.current);
      }
      clearActivityTimerRef.current = window.setTimeout(() => {
        if (!disposed) {
          setActivity((prev) => (prev && !prev.active ? null : prev));
        }
      }, ms);
    };

    const connect = () => {
      if (disposed) return;
      const wsPath = `/ws/projects/${encodeURIComponent(projectName)}/events`;
      ws = new WebSocket(buildWsUrl(wsPath));

      ws.onopen = () => {
        if (disposed) return;
        attempt = 0;
        setConnected(true);
      };

      ws.onmessage = (msg) => {
        if (disposed) return;
        try {
          const parsed = JSON.parse(String(msg.data)) as ProjectEventMessage;

          if (parsed.type === 'connected') {
            setConnected(true);
            if (parsed.activity?.active) {
              setActivity(parsed.activity);
            }
            return;
          }

          if (parsed.type === 'agent_activity') {
            const next = parsed.activity ?? null;
            setActivity(next);
            if (next && !next.active) {
              if (typeof next.transition_index === 'number') {
                setRecentlyUpdatedTransition(next.transition_index);
                if (clearHighlightTimerRef.current !== null) {
                  window.clearTimeout(clearHighlightTimerRef.current);
                }
                clearHighlightTimerRef.current = window.setTimeout(() => {
                  if (!disposed) setRecentlyUpdatedTransition(null);
                }, 4000);
              }
              scheduleActivityClear(next.status === 'failed' ? 5000 : 3000);
            }
            return;
          }

          if (parsed.type === 'project_changed' && Array.isArray(parsed.scopes)) {
            const scopes = parsed.scopes;
            setLastScopes(scopes);
            setRevision((r) => r + 1);
            setScopeRevisions((prev) => {
              const next = { ...prev };
              for (const s of scopes) {
                if (s in next) next[s] += 1;
              }
              return next;
            });
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        if (disposed) return;
        setConnected(false);
        attempt += 1;
        const delay = Math.min(5000, 500 * Math.pow(1.5, Math.min(attempt, 6)));
        reconnectTimerRef.current = window.setTimeout(connect, delay);
      };

      ws.onerror = () => {
        // onclose handles reconnect
      };
    };

    connect();

    return () => {
      disposed = true;
      clearTimers();
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
  }, [enabled, projectName]);

  return {
    connected,
    activity,
    revision,
    scopeRevisions,
    lastScopes,
    recentlyUpdatedTransition,
  };
}
