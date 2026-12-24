import React, { useEffect, useState } from 'react';
import { Archive, CheckCircle2, Download, HardDrive, Loader2, Sparkles, X } from 'lucide-react';
import {
  type ArchiveEstimate,
  type ArchiveMode,
  estimateProjectArchive,
  getProjectExportJobDownloadUrl,
  startProjectExportJob,
} from '../api/client';
import { normalizeProgress, watchJobWs } from '../api/ws';
import { useI18n } from '../i18n';

interface Props {
  projectName: string;
  onClose: () => void;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let val = bytes;
  let i = 0;
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024;
    i += 1;
  }
  return i === 0 ? `${Math.round(val)} B` : `${val.toFixed(1)} ${units[i]}`;
}

const MODE_OPTIONS: Array<{
  mode: ArchiveMode;
  titleKey: 'archive.liteTitle' | 'archive.workingTitle' | 'archive.fullTitle';
  descKey: 'archive.liteDesc' | 'archive.workingDesc' | 'archive.fullDesc';
  icon: React.ReactNode;
  recommended?: boolean;
}> = [
  {
    mode: 'lite',
    titleKey: 'archive.liteTitle',
    descKey: 'archive.liteDesc',
    icon: <Archive className="h-4 w-4 text-cyan-400" />,
    recommended: true,
  },
  {
    mode: 'working',
    titleKey: 'archive.workingTitle',
    descKey: 'archive.workingDesc',
    icon: <Sparkles className="h-4 w-4 text-emerald-400" />,
  },
  {
    mode: 'full',
    titleKey: 'archive.fullTitle',
    descKey: 'archive.fullDesc',
    icon: <HardDrive className="h-4 w-4 text-fuchsia-400" />,
  },
];

export const ArchiveExportModal: React.FC<Props> = ({ projectName, onClose }) => {
  const { t } = useI18n();
  const [selectedMode, setSelectedMode] = useState<ArchiveMode>('lite');
  const [estimate, setEstimate] = useState<ArchiveEstimate | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [packing, setPacking] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressMsg, setProgressMsg] = useState('');
  const [downloadUrl, setDownloadUrl] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setErrorMsg(null);
    estimateProjectArchive(projectName)
      .then((res) => {
        if (active) setEstimate(res);
      })
      .catch((err) => {
        if (active) setErrorMsg(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [projectName]);

  const triggerDownload = (url: string, filename: string) => {
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleDownload = async () => {
    setErrorMsg(null);
    setDownloadUrl(null);
    setPacking(true);
    setProgressPct(0);
    setProgressMsg(t('archive.packing'));
    try {
      const job = await startProjectExportJob(projectName, selectedMode);
      await watchJobWs(job.ws_url, (ev) => {
        setProgressPct(normalizeProgress(ev.progress));
        if (ev.message) setProgressMsg(ev.message);
      });
      const url = getProjectExportJobDownloadUrl(projectName, job.job_id);
      setProgressPct(100);
      setDownloadUrl(url);
      triggerDownload(url, `${projectName}_${selectedMode}.dijay.zip`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setPacking(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={() => {
        if (!packing) onClose();
      }}
    >
      <div
        className="w-full max-w-lg rounded-2xl border border-zinc-800 bg-zinc-950 p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <h3 className="text-lg font-bold text-zinc-100">
              {t('archive.title', { name: projectName })}
            </h3>
            <p className="mt-1 text-xs text-zinc-400">{t('archive.desc')}</p>
          </div>
          <button
            type="button"
            disabled={packing}
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-zinc-900 hover:text-zinc-200 disabled:opacity-40"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {errorMsg && (
          <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            {errorMsg}
          </div>
        )}

        <div className="mt-5 space-y-2.5">
          {MODE_OPTIONS.map((opt) => {
            const info = estimate?.modes[opt.mode];
            const active = selectedMode === opt.mode;
            return (
              <button
                key={opt.mode}
                type="button"
                disabled={packing}
                onClick={() => {
                  setSelectedMode(opt.mode);
                  setDownloadUrl(null);
                  setProgressPct(0);
                }}
                className={`flex w-full items-start gap-3 rounded-xl border p-3.5 text-left transition disabled:cursor-not-allowed disabled:opacity-60 ${
                  active
                    ? 'border-cyan-500/70 bg-cyan-500/10'
                    : 'border-zinc-800 bg-zinc-900/50 hover:border-zinc-700'
                }`}
              >
                <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-950">
                  {opt.icon}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-semibold text-zinc-100">{t(opt.titleKey)}</span>
                      {opt.recommended && (
                        <span className="rounded-full border border-cyan-500/35 bg-cyan-500/15 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
                          {t('archive.recommended')}
                        </span>
                      )}
                    </div>
                    <span className="font-mono text-xs text-zinc-300">
                      {loading ? (
                        <span className="inline-flex items-center gap-1 text-zinc-500">
                          <Loader2 className="h-3 w-3 animate-spin" />
                        </span>
                      ) : info ? (
                        `${formatBytes(info.total_bytes)} · ${t('archive.fileCount', { count: info.file_count })}`
                      ) : (
                        '—'
                      )}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-zinc-400">{t(opt.descKey)}</p>
                </div>
              </button>
            );
          })}
        </div>

        {(packing || downloadUrl) && (
          <div className="mt-5 rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 font-semibold text-zinc-200">
                {packing ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                    {t('archive.packing')}
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    {t('archive.ready')}
                  </>
                )}
              </span>
              <span className="font-mono font-bold text-cyan-300">{progressPct}%</span>
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className={`h-full rounded-full transition-all duration-150 ${
                  downloadUrl
                    ? 'bg-gradient-to-r from-emerald-400 to-cyan-400'
                    : 'bg-gradient-to-r from-cyan-400 to-fuchsia-400'
                }`}
                style={{ width: `${Math.max(packing ? 3 : 0, progressPct)}%` }}
              />
            </div>
            {progressMsg && (
              <p className="mt-2 truncate font-mono text-[11px] text-zinc-400" title={progressMsg}>
                {progressMsg}
              </p>
            )}
          </div>
        )}

        <div className="mt-6 flex items-center justify-end gap-2.5">
          <button
            type="button"
            disabled={packing}
            onClick={onClose}
            className="rounded-xl border border-zinc-800 bg-zinc-900 px-4 py-2 text-xs font-semibold text-zinc-300 transition hover:bg-zinc-800 disabled:opacity-40"
          >
            {downloadUrl ? t('archive.close') : t('archive.cancel')}
          </button>
          {downloadUrl ? (
            <button
              type="button"
              onClick={() => triggerDownload(downloadUrl, `${projectName}_${selectedMode}.dijay.zip`)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-emerald-400 to-cyan-400 px-4 py-2 text-xs font-bold text-zinc-950 shadow-lg shadow-emerald-500/20 transition hover:brightness-110"
            >
              <Download className="h-4 w-4" />
              {t('archive.downloadAgain')}
            </button>
          ) : (
            <button
              type="button"
              disabled={packing || loading}
              onClick={() => void handleDownload()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-4 py-2 text-xs font-bold text-zinc-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {packing ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Download className="h-4 w-4" />
              )}
              {packing ? `${progressPct}%` : t('archive.download')}
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
