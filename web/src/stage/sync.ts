import type {
  StageCommandMessage,
  StageStateSyncMessage,
  StageTelemetryFrame,
} from './types';

export type StageSyncRole = 'deck' | 'stage';

export interface StageSyncStatus {
  wsConnected: boolean;
  activeProject: string | null;
  deckOnline: boolean;
}

export interface StageSyncCallbacks {
  onTelemetry?: (frame: StageTelemetryFrame) => void;
  onCommand?: (cmd: StageCommandMessage) => void;
  onStageState?: (state: StageStateSyncMessage) => void;
  onStatusChange?: (status: StageSyncStatus) => void;
}

const BROADCAST_CHANNEL_NAME = 'dijay-stage-realtime-v1';

/**
 * Dual-transport real-time bridge:
 * 1. Backend WebSocket (`/ws/stage` or `/ws/projects/:slug/stage`) — works across
 *    tabs, browsers, and separate LAN laptops.
 * 2. BroadcastChannel — <2ms same-machine 60fps accelerator when LiveDeck and Stage
 *    run on extended displays of the same browser.
 */
export class StageSyncClient {
  private readonly projectName: string | null;
  private readonly role: StageSyncRole;
  private readonly callbacks: StageSyncCallbacks;

  private ws: WebSocket | null = null;
  private bc: BroadcastChannel | null = null;
  private reconnectTimer: number | null = null;
  private closed = false;
  private lastTelemetrySeq = -1;
  private lastTelemetryTs = 0;

  private status: StageSyncStatus = {
    wsConnected: false,
    activeProject: null,
    deckOnline: false,
  };

  constructor(
    projectName: string | null,
    role: StageSyncRole,
    callbacks: StageSyncCallbacks,
  ) {
    this.projectName = projectName;
    this.role = role;
    this.callbacks = callbacks;
    this.setupBroadcastChannel();
    this.connectWs();
  }

  private emitStatus() {
    this.callbacks.onStatusChange?.({ ...this.status });
  }

  private setupBroadcastChannel() {
    if (typeof window === 'undefined' || typeof BroadcastChannel === 'undefined') {
      return;
    }
    try {
      const bc = new BroadcastChannel(BROADCAST_CHANNEL_NAME);
      bc.onmessage = (ev: MessageEvent) => {
        if (ev.data && typeof ev.data === 'object') {
          this.handleIncoming(ev.data as Record<string, unknown>);
        }
      };
      this.bc = bc;
    } catch {
      this.bc = null;
    }
  }

  private connectWs() {
    if (this.closed || typeof window === 'undefined') return;
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const basePath = this.projectName
      ? `/ws/projects/${encodeURIComponent(this.projectName)}/stage`
      : '/ws/stage';
    const url = `${protocol}//${window.location.host}${basePath}?role=${this.role}`;

    try {
      const ws = new WebSocket(url);
      this.ws = ws;

      ws.onopen = () => {
        if (this.closed) {
          ws.close();
          return;
        }
        this.status.wsConnected = true;
        this.emitStatus();
      };

      ws.onmessage = (ev: MessageEvent) => {
        if (typeof ev.data !== 'string') return;
        try {
          const parsed = JSON.parse(ev.data) as Record<string, unknown>;
          this.handleIncoming(parsed);
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        this.status.wsConnected = false;
        this.emitStatus();
        if (!this.closed) {
          this.reconnectTimer = window.setTimeout(() => this.connectWs(), 1500);
        }
      };

      ws.onerror = () => {
        // onclose will schedule reconnect
      };
    } catch {
      if (!this.closed) {
        this.reconnectTimer = window.setTimeout(() => this.connectWs(), 2000);
      }
    }
  }

  private handleIncoming(msg: Record<string, unknown>) {
    const type = msg.type;
    if (type === 'stage_connected') {
      const activeProj = typeof msg.active_project === 'string' ? msg.active_project : null;
      const deckClients = typeof msg.deck_clients === 'number' ? msg.deck_clients : 0;
      this.status.activeProject = activeProj;
      this.status.deckOnline = deckClients > 0 || Boolean(activeProj);
      this.emitStatus();
      return;
    }

    if (type === 'telemetry') {
      const frame = msg as unknown as StageTelemetryFrame;
      // Filter if this client is pinned to a specific project
      if (this.projectName && frame.project && frame.project !== this.projectName) {
        return;
      }
      // Deduplicate when both BroadcastChannel and WebSocket deliver the same frame
      if (frame.seq === this.lastTelemetrySeq && Math.abs(frame.ts - this.lastTelemetryTs) < 500) {
        return;
      }
      this.lastTelemetrySeq = frame.seq;
      this.lastTelemetryTs = frame.ts;

      const changed =
        !this.status.deckOnline ||
        (frame.project && this.status.activeProject !== frame.project);
      if (changed) {
        this.status.deckOnline = true;
        if (frame.project) {
          this.status.activeProject = frame.project;
        }
        this.emitStatus();
      }
      this.callbacks.onTelemetry?.(frame);
      return;
    }

    if (type === 'command') {
      const cmd = msg as unknown as StageCommandMessage;
      if (this.projectName && cmd.project && cmd.project !== this.projectName) {
        return;
      }
      this.callbacks.onCommand?.(cmd);
      return;
    }

    if (type === 'stage_state') {
      const st = msg as unknown as StageStateSyncMessage;
      if (this.projectName && st.project && st.project !== this.projectName) {
        return;
      }
      this.callbacks.onStageState?.(st);
    }
  }

  public sendTelemetry(frame: StageTelemetryFrame) {
    if (this.closed) return;
    if (this.bc) {
      try {
        this.bc.postMessage(frame);
      } catch {
        // ignore
      }
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      // Avoid saturating socket send buffer on slow Wi-Fi
      if (this.ws.bufferedAmount < 64 * 1024) {
        try {
          this.ws.send(JSON.stringify(frame));
        } catch {
          // ignore
        }
      }
    }
  }

  public sendCommand(cmd: Omit<StageCommandMessage, 'type'>) {
    if (this.closed) return;
    const payload: StageCommandMessage = {
      type: 'command',
      project: cmd.project ?? this.projectName,
      patch: cmd.patch,
      strobe: cmd.strobe,
      triggerBurst: cmd.triggerBurst,
      logoUpdated: cmd.logoUpdated,
    };
    if (this.bc) {
      try {
        this.bc.postMessage(payload);
      } catch {
        // ignore
      }
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify(payload));
      } catch {
        // ignore
      }
    }
  }

  public sendStageState(state: Omit<StageStateSyncMessage, 'type'>) {
    if (this.closed) return;
    const payload: StageStateSyncMessage = {
      type: 'stage_state',
      project: state.project ?? this.projectName,
      config: state.config,
    };
    if (this.bc) {
      try {
        this.bc.postMessage(payload);
      } catch {
        // ignore
      }
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify(payload));
      } catch {
        // ignore
      }
    }
  }

  public close() {
    this.closed = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.bc) {
      try {
        this.bc.close();
      } catch {
        // ignore
      }
      this.bc = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
  }
}
