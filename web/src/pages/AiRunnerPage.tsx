import React, { useMemo, useState } from 'react';
import {
  Cpu,
  Server,
  Play,
  CheckCircle2,
  Sparkles,
  Wand2,
  AlertTriangle,
  ShieldCheck,
  Terminal,
  Info,
  Bot,
} from 'lucide-react';
import { checkVastServer, triggerEnhanceJob, triggerUpscaleJob, type VastCheckResult } from '../api/client';
import { normalizeProgress, watchJobWs } from '../api/ws';
import { useI18n } from '../i18n';
import type { JobProgressEvent, StemPreset, TrackView } from '../types/dijay';

interface Props {
  projectName: string;
  tracks: TrackView[];
  onRefresh: () => Promise<void>;
  onNextStep: () => void;
}

interface ParsedSshPreview {
  host: string;
  port: number;
  user: string;
  key?: string;
}

const SSH_OPTS_WITH_ARG = new Set([
  '-b', '-B', '-c', '-D', '-E', '-e', '-F', '-I', '-i',
  '-J', '-L', '-l', '-m', '-O', '-o', '-p', '-Q', '-R',
  '-S', '-W', '-w',
]);

function tokenizeShell(input: string): string[] {
  const tokens: string[] = [];
  const regex = /"([^"\\]*(?:\\.[^"\\]*)*)"|'([^']*)'|(\S+)/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(input)) !== null) {
    tokens.push(match[1] ?? match[2] ?? match[3]);
  }
  return tokens;
}

function parseSshCommandPreview(cmd: string): ParsedSshPreview | null {
  const raw = cmd.trim();
  if (!raw) return null;
  const tokens = tokenizeShell(raw);
  if (tokens.length === 0) return null;

  let idx = 0;
  const first = tokens[0].split(/[\\/]/).pop()?.toLowerCase();
  if (first === 'ssh' || first === 'ssh.exe') {
    idx = 1;
  }

  let port: number | undefined;
  let user: string | undefined;
  let key: string | undefined;
  let target: string | undefined;

  while (idx < tokens.length) {
    const tok = tokens[idx];
    if (tok === '--') {
      target = tokens[idx + 1];
      break;
    }
    if (tok.startsWith('-') && tok.length > 1) {
      const opt = tok.slice(0, 2);
      const attached = tok.slice(2);
      if (SSH_OPTS_WITH_ARG.has(opt)) {
        const val = attached || tokens[++idx];
        if (!val) return null;
        if (opt === '-p') {
          const parsedPort = Number(val);
          if (!Number.isInteger(parsedPort) || parsedPort < 1 || parsedPort > 65535) return null;
          port = parsedPort;
        } else if (opt === '-l') {
          user = val;
        } else if (opt === '-i') {
          key = val;
        }
      }
      idx += 1;
      continue;
    }
    target = tok;
    break;
  }

  if (!target) return null;

  let host = target;
  if (host.startsWith('ssh://')) {
    try {
      const u = new URL(host);
      if (u.username && !user) user = u.username;
      if (u.port && !port) port = Number(u.port);
      host = u.hostname;
    } catch {
      return null;
    }
  } else {
    if (host.includes('@')) {
      const atIdx = host.lastIndexOf('@');
      const uPart = host.slice(0, atIdx);
      host = host.slice(atIdx + 1);
      if (uPart && !user) user = uPart;
    }
    const colonParts = host.split(':');
    if (colonParts.length === 2 && /^\d+$/.test(colonParts[1])) {
      host = colonParts[0];
      if (!port) port = Number(colonParts[1]);
    }
  }

  host = host.trim();
  if (!host) return null;

  return {
    host,
    port: port ?? 22,
    user: (user || 'root').trim() || 'root',
    key,
  };
}

export const AiRunnerPage: React.FC<Props> = ({
  projectName,
  tracks,
  onRefresh,
  onNextStep,
}) => {
  const { t } = useI18n();
  const [mode, setMode] = useState<'local' | 'vast_ssh'>('local');
  const [preset, setPreset] = useState<StemPreset>('pro_hybrid');
  const [forceApollo, setForceApollo] = useState(false);
  const [runAnalysis, setRunAnalysis] = useState(true);
  const [sshCommand, setSshCommand] = useState('');

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [logs, setLogs] = useState<JobProgressEvent[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [completed, setCompleted] = useState(false);
  const [pendingFallback, setPendingFallback] = useState<{
    action: 'upscale' | 'enhance';
    vastCheck: VastCheckResult;
  } | null>(null);

  const parsedSsh = useMemo(() => parseSshCommandPreview(sshCommand), [sshCommand]);

  const decodedCount = tracks.filter((t) => t.audit?.decoded_path).length;
  const losslessCount = tracks.filter(
    (t) => t.audit?.source_tier === 'lossless_verified' && !t.audit?.needs_apollo,
  ).length;
  const needsUpscaleCount = tracks.filter(
    (t) => t.audit?.decoded_path && (forceApollo || t.audit.needs_apollo || t.audit.force_apollo),
  ).length;
  const cachedApolloCount = tracks.filter((t) => t.has_apollo).length;
  const cachedStemsCount = tracks.filter((t) => t.has_stems).length;
  const cachedDossierCount = tracks.filter((t) => t.has_dossier).length;

  const executeEnhance = async (execMode: 'local' | 'vast_ssh') => {
    setRunning(true);
    setErrorMsg(null);
    setCompleted(false);
    setPendingFallback(null);
    setProgress(5);
    setLogs([]);

    try {
      const job = await triggerEnhanceJob(projectName, {
        mode: execMode,
        preset,
        force_apollo: forceApollo,
        fallback_to_local: execMode === 'local',
        ssh_command: execMode === 'vast_ssh' && sshCommand.trim() ? sshCommand.trim() : undefined,
        run_analysis: runAnalysis,
      });

      await watchJobWs(job.ws_url, (ev) => {
        setLogs((prev) => [...prev, ev]);
        if (typeof ev.progress === 'number') {
          setProgress(normalizeProgress(ev.progress));
        }
      });

      setCompleted(true);
      await onRefresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const executeUpscale = async (execMode: 'local' | 'vast_ssh') => {
    setRunning(true);
    setErrorMsg(null);
    setCompleted(false);
    setPendingFallback(null);
    setProgress(5);
    setLogs([]);

    try {
      const job = await triggerUpscaleJob(projectName, {
        mode: execMode,
        local_device: 'auto',
        fallback_to_local: execMode === 'local',
        force_apollo: forceApollo,
        ssh_command: execMode === 'vast_ssh' && sshCommand.trim() ? sshCommand.trim() : undefined,
      });

      await watchJobWs(job.ws_url, (ev) => {
        setLogs((prev) => [...prev, ev]);
        if (typeof ev.progress === 'number') {
          setProgress(normalizeProgress(ev.progress));
        }
      });

      setCompleted(true);
      await onRefresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const checkExternalGpuAndRun = async (action: 'upscale' | 'enhance') => {
    setErrorMsg(null);
    setPendingFallback(null);

    if (mode === 'local') {
      if (action === 'upscale') await executeUpscale('local');
      else await executeEnhance('local');
      return;
    }

    setRunning(true);
    try {
      const check = await checkVastServer({
        ssh_command: sshCommand.trim() || undefined,
        probe_ssh: true,
      });
      if (!check.available) {
        setPendingFallback({ action, vastCheck: check });
        setRunning(false);
        return;
      }
      if (action === 'upscale') await executeUpscale('vast_ssh');
      else await executeEnhance('vast_ssh');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setRunning(false);
    }
  };

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    await checkExternalGpuAndRun('enhance');
  };

  return (
    <div className="space-y-6">
      {/* Cache Summary */}
      <div className="grid gap-3 sm:grid-cols-4">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="text-xs text-zinc-400">{t('ai.statDecoded')}</div>
          <div className="mt-1 text-2xl font-bold text-zinc-100">
            {decodedCount}/{tracks.length}
          </div>
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="text-xs text-zinc-400">{t('ai.statApollo')}</div>
          <div className="mt-1 text-2xl font-bold text-amber-300">
            {cachedApolloCount}/{tracks.length}
          </div>
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="text-xs text-zinc-400">{t('ai.statStems')}</div>
          <div className="mt-1 text-2xl font-bold text-cyan-300">
            {cachedStemsCount}/{tracks.length}
          </div>
        </div>
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="text-xs text-zinc-400">{t('ai.statDossiers')}</div>
          <div className="mt-1 text-2xl font-bold text-emerald-300">
            {cachedDossierCount}/{tracks.length}
          </div>
        </div>
      </div>

      {/* Runner Form */}
      <form
        onSubmit={handleRun}
        className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-6 space-y-5"
      >
        <div className="flex items-center gap-2">
          <Sparkles className="h-5 w-5 text-cyan-400" />
          <h2 className="text-base font-semibold text-zinc-100">
            {t('ai.configTitle')}
          </h2>
        </div>

        {/* Mode Selector */}
        <div className="grid gap-3 sm:grid-cols-2">
          <button
            type="button"
            onClick={() => {
              setMode('local');
              setPendingFallback(null);
            }}
            className={`flex items-start gap-3 rounded-xl border p-4 text-left transition ${
              mode === 'local'
                ? 'border-cyan-500 bg-cyan-500/10'
                : 'border-zinc-800 bg-zinc-950/60 hover:border-zinc-700'
            }`}
          >
            <Cpu className="mt-0.5 h-5 w-5 text-cyan-400" />
            <div>
              <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                {t('ai.modeLocalTitle')}
                <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                  {t('ai.modeLocalBadge')}
                </span>
              </div>
              <p className="mt-1 text-xs text-zinc-400">
                {t('ai.modeLocalDesc')}
              </p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => {
              setMode('vast_ssh');
              setPendingFallback(null);
            }}
            className={`flex items-start gap-3 rounded-xl border p-4 text-left transition ${
              mode === 'vast_ssh'
                ? 'border-cyan-500 bg-cyan-500/10'
                : 'border-zinc-800 bg-zinc-950/60 hover:border-zinc-700'
            }`}
          >
            <Server className="mt-0.5 h-5 w-5 text-amber-400" />
            <div>
              <div className="text-sm font-semibold text-zinc-100">{t('ai.modeSshTitle')}</div>
              <p className="mt-1 text-xs text-zinc-400">
                {t('ai.modeSshDesc')}
              </p>
            </div>
          </button>
        </div>

        {/* Lossless auto-skip notice */}
        {losslessCount > 0 && !forceApollo && (
          <div className="flex items-center gap-2.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
            <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>
              {t('ai.losslessNoticePrefix')} <strong>{losslessCount}</strong>{' '}
              {t('ai.losslessNoticeMid')} <strong>{needsUpscaleCount}</strong>{' '}
              {t('ai.losslessNoticeSuffix')}
            </span>
          </div>
        )}

        {/* External Rented GPU SSH Command Input */}
        {mode === 'vast_ssh' && (
          <div className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-950/70 p-4">
            <label className="block text-xs">
              <span className="flex items-center gap-1.5 font-medium text-zinc-200">
                <Terminal className="h-3.5 w-3.5 text-amber-400" />
                {t('ai.sshLabel')}
              </span>
              <input
                type="text"
                value={sshCommand}
                onChange={(e) => setSshCommand(e.target.value)}
                placeholder={t('ai.sshPlaceholder')}
                className="mt-1.5 w-full rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-cyan-500 focus:outline-none"
              />
            </label>

            {sshCommand.trim() && (
              <div className="text-xs">
                {parsedSsh ? (
                  <div className="inline-flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] text-emerald-200">
                    <span>
                      {t('ai.sshDetected')} <strong>{parsedSsh.user}@{parsedSsh.host}</strong>
                    </span>
                    <span className="text-emerald-400/70">·</span>
                    <span>{t('ai.sshPort', { port: parsedSsh.port })}</span>
                    {parsedSsh.key && (
                      <>
                        <span className="text-emerald-400/70">·</span>
                        <span>{t('ai.sshKey', { key: parsedSsh.key })}</span>
                      </>
                    )}
                  </div>
                ) : (
                  <div className="text-[11px] text-amber-300">
                    {t('ai.sshInvalid')}
                  </div>
                )}
              </div>
            )}

            {/* Auth Note */}
            <div className="flex items-start gap-2 rounded-lg border border-amber-500/25 bg-amber-500/5 px-3 py-2.5 text-xs text-zinc-300">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <p className="leading-relaxed">
                <strong className="text-amber-200">{t('ai.sshAuthTitle')}</strong>{' '}
                {t('ai.sshAuthBody')}
              </p>
            </div>

            {/* Auto-provision Vast.ai via Agent Note */}
            <div className="flex items-start gap-2 rounded-lg border border-cyan-500/25 bg-cyan-500/5 px-3 py-2.5 text-xs text-zinc-300">
              <Bot className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
              <p className="leading-relaxed">
                <strong className="text-cyan-200">{t('ai.vastTitle')}</strong>{' '}
                {t('ai.vastBody')}
              </p>
            </div>
          </div>
        )}

        {/* Options */}
        <div className="flex flex-wrap items-center gap-6 text-xs text-zinc-200">
          <label className="flex items-center gap-2">
            <span className="text-zinc-400">{t('ai.stemPreset')}</span>
            <select
              value={preset}
              onChange={(e) => setPreset(e.target.value as StemPreset)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
            >
              <option value="pro_hybrid">{t('ai.presetPro')}</option>
              <option value="fast_demucs">{t('ai.presetFast')}</option>
            </select>
          </label>

          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={forceApollo}
              onChange={(e) => setForceApollo(e.target.checked)}
              className="rounded border-zinc-700 bg-zinc-950 text-cyan-500"
            />
            <span>{t('ai.forceApollo')}</span>
          </label>

          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={runAnalysis}
              onChange={(e) => setRunAnalysis(e.target.checked)}
              className="rounded border-zinc-700 bg-zinc-950 text-cyan-500"
            />
            <span>{t('ai.runAnalysis')}</span>
          </label>
        </div>

        {/* External GPU unavailable confirmation prompt */}
        {pendingFallback && (
          <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-xs text-amber-100 space-y-3">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <div>
                <div className="font-semibold text-amber-200">
                  {t('ai.unavailableTitle')}
                </div>
                <p className="mt-1 text-amber-100/90">
                  {pendingFallback.vastCheck.reason}{' '}
                  {t('ai.unavailablePrompt', { device: pendingFallback.vastCheck.local_device_label })}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => {
                  if (pendingFallback.action === 'upscale') void executeUpscale('local');
                  else void executeEnhance('local');
                }}
                className="rounded-lg bg-amber-400 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-300"
              >
                {t('ai.runOnDevice', { device: pendingFallback.vastCheck.local_device_label })}
              </button>
              <button
                type="button"
                onClick={() => setPendingFallback(null)}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-3.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
              >
                {t('ai.cancel')}
              </button>
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={running || decodedCount === 0}
              onClick={() => void checkExternalGpuAndRun('upscale')}
              className="inline-flex items-center gap-2 rounded-xl border border-amber-500/50 bg-amber-500/15 px-4 py-2.5 text-sm font-semibold text-amber-200 transition hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Wand2 className="h-4 w-4" />
              {running ? t('ai.running') : t('ai.btnUpscaleOnly')}
            </button>

            <button
              type="submit"
              disabled={running || decodedCount === 0}
              className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Play className="h-4 w-4" />
              {running ? t('ai.runningPipeline') : t('ai.btnEnhance')}
            </button>
          </div>

          {cachedDossierCount > 0 && (
            <button
              type="button"
              onClick={onNextStep}
              className="rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400"
            >
              {t('ai.nextDeck')}
            </button>
          )}
        </div>
      </form>

      {/* Realtime WS Log Panel */}
      {(running || logs.length > 0 || errorMsg || completed) && (
        <div className="rounded-2xl border border-zinc-800 bg-zinc-950 p-5">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              {completed && <CheckCircle2 className="h-4 w-4 text-emerald-400" />}
              <span>{t('ai.wsLogTitle')}</span>
            </div>
            <span className="font-mono text-xs text-cyan-400">{progress}%</span>
          </div>
          <div className="mb-4 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
            <div
              className={`h-full transition-all duration-300 ${
                errorMsg ? 'bg-rose-500' : completed ? 'bg-emerald-500' : 'bg-cyan-500'
              }`}
              style={{ width: `${progress}%` }}
            />
          </div>

          {errorMsg && (
            <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
              {errorMsg}
            </div>
          )}

          <div className="max-h-64 space-y-1.5 overflow-y-auto rounded-xl border border-zinc-800 bg-black/60 p-3 font-mono text-xs">
            {logs.map((ev, i) => (
              <div key={i} className="flex items-start gap-2 text-zinc-300">
                <span className="shrink-0 text-cyan-400">[{ev.stage || ev.step || ev.status}]</span>
                <span>{ev.message}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
