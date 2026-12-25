import React from 'react';
import { AlertCircle, CheckCircle2, Sparkles } from 'lucide-react';
import { useI18n } from '../i18n';
import type { AgentActivityState } from '../types/dijay';

interface Props {
  connected: boolean;
  activity: AgentActivityState | null;
}

export const AgentActivityIndicator: React.FC<Props> = ({ connected, activity }) => {
  const { t } = useI18n();

  if (activity?.active) {
    return (
      <div
        role="status"
        aria-live="polite"
        title={activity.tool}
        className="inline-flex items-center gap-2 rounded-xl border border-cyan-400/50 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 shadow-lg shadow-cyan-500/15 animate-agent-card-active"
      >
        <span className="flex h-3.5 items-end gap-[2px]" aria-hidden="true">
          <span className="h-3 w-[3px] rounded-full bg-cyan-300 animate-agent-eq-1" />
          <span className="h-3.5 w-[3px] rounded-full bg-fuchsia-300 animate-agent-eq-2" />
          <span className="h-2.5 w-[3px] rounded-full bg-emerald-300 animate-agent-eq-3" />
        </span>
        <Sparkles className="h-3.5 w-3.5 text-cyan-300 animate-pulse" />
        <span className="max-w-[200px] truncate">{activity.message || t('sync.agentWorking')}</span>
      </div>
    );
  }

  if (activity && !activity.active && activity.status === 'failed') {
    return (
      <div
        role="status"
        aria-live="polite"
        title={activity.error || activity.message}
        className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 text-xs font-semibold text-rose-200"
      >
        <AlertCircle className="h-3.5 w-3.5 text-rose-300" />
        <span className="max-w-[180px] truncate">{t('sync.agentFailed')}</span>
      </div>
    );
  }

  if (activity && !activity.active && activity.status === 'completed') {
    return (
      <div
        role="status"
        aria-live="polite"
        title={activity.message}
        className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 transition"
      >
        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-300" />
        <span>{t('sync.agentDone')}</span>
      </div>
    );
  }

  return (
    <div
      className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-[11px] font-medium ${
        connected
          ? 'border-emerald-500/25 bg-emerald-500/10 text-emerald-300/90'
          : 'border-zinc-800 bg-zinc-900/80 text-zinc-500'
      }`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          connected ? 'bg-emerald-400 animate-pulse' : 'bg-zinc-600'
        }`}
      />
      <span>{connected ? t('sync.live') : t('sync.offline')}</span>
    </div>
  );
};
