import React, { useState } from 'react';
import { FolderOpen, HardDrive, Loader2, Upload, X } from 'lucide-react';
import {
  pickLocalArchive,
  startLocalArchiveImportJob,
} from '../api/client';
import { normalizeProgress, watchJobWs } from '../api/ws';
import { useI18n } from '../i18n';

interface Props {
  onClose: () => void;
  onImported: (projectName: string) => Promise<void>;
  onFallbackBrowserUpload: () => void;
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

export const ArchiveImportModal: React.FC<Props> = ({
  onClose,
  onImported,
  onFallbackBrowserUpload,
}) => {
  const { t } = useI18n();
  const [archivePath, setArchivePath] = useState('');
  const [fileSize, setFileSize] = useState<number | null>(null);
  const [projectName, setProjectName] = useState('');
  const [browsing, setBrowsing] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressMsg, setProgressMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleBrowse = async () => {
    setErrorMsg(null);
    setBrowsing(true);
    try {
      const res = await pickLocalArchive();
      if (!res.cancelled && res.path) {
        setArchivePath(res.path);
        setFileSize(res.size_bytes ?? null);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (message.includes('501') || message.toLowerCase().includes('unavailable')) {
        setErrorMsg(t('archive.importPickerUnavailable'));
      } else {
        setErrorMsg(message);
      }
    } finally {
      setBrowsing(false);
    }
  };

  const handleImport = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = archivePath.trim();
    if (!cleaned) {
      setErrorMsg(t('archive.importPathRequired'));
      return;
    }
    setErrorMsg(null);
    setExtracting(true);
    setProgressPct(0);
    setProgressMsg(t('archive.importExtracting'));

    try {
      const job = await startLocalArchiveImportJob({
        archive_path: cleaned,
        project_name: projectName.trim() || undefined,
        overwrite: false,
        auto_rename: true,
      });
      const finalEvent = await watchJobWs(job.ws_url, (ev) => {
        setProgressPct(normalizeProgress(ev.progress));
        if (ev.message) setProgressMsg(ev.message);
      });
      setProgressPct(100);
      const resultObj = finalEvent?.result as { import?: { project_name?: string } } | undefined;
      const importedSlug = resultObj?.import?.project_name;
      if (!importedSlug) {
        throw new Error('Import completed without project name.');
      }
      await onImported(importedSlug);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setExtracting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={() => {
        if (!extracting && !browsing) onClose();
      }}
    >
      <div
        className="w-full max-w-lg rounded-2xl border border-zinc-800 bg-zinc-950 p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-cyan-500/35 bg-cyan-500/10 text-cyan-400">
              <HardDrive className="h-4.5 w-4.5" />
            </div>
            <div>
              <h3 className="text-lg font-bold text-zinc-100">{t('archive.importTitle')}</h3>
              <p className="mt-1 text-xs leading-relaxed text-zinc-400">{t('archive.importDesc')}</p>
            </div>
          </div>
          <button
            type="button"
            disabled={extracting || browsing}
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

        <form onSubmit={(e) => void handleImport(e)} className="mt-5 space-y-4">
          <div>
            <label className="mb-1.5 block text-xs font-semibold text-zinc-300">
              {t('archive.importPathLabel')}
            </label>
            <div className="flex gap-2">
              <input
                type="text"
                disabled={extracting}
                value={archivePath}
                onChange={(e) => {
                  setArchivePath(e.target.value);
                  setFileSize(null);
                }}
                placeholder={t('archive.importPathPlaceholder')}
                className="min-w-0 flex-1 rounded-xl border border-zinc-800 bg-zinc-900/90 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-cyan-500 focus:outline-none disabled:opacity-60"
              />
              <button
                type="button"
                disabled={extracting || browsing}
                onClick={() => void handleBrowse()}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-semibold text-zinc-200 transition hover:border-cyan-500/60 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {browsing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                ) : (
                  <FolderOpen className="h-3.5 w-3.5 text-cyan-400" />
                )}
                {browsing ? t('archive.importBrowsing') : t('archive.importBrowse')}
              </button>
            </div>
            {fileSize !== null && (
              <p className="mt-1.5 font-mono text-[11px] text-emerald-400">
                {formatBytes(fileSize)}
              </p>
            )}
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-semibold text-zinc-300">
              {t('archive.importNameLabel')}
            </label>
            <input
              type="text"
              disabled={extracting}
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              placeholder={t('archive.importNamePlaceholder')}
              className="w-full rounded-xl border border-zinc-800 bg-zinc-900/90 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-cyan-500 focus:outline-none disabled:opacity-60"
            />
          </div>

          {extracting && (
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="inline-flex items-center gap-1.5 font-semibold text-zinc-200">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                  {t('archive.importExtracting')}
                </span>
                <span className="font-mono font-bold text-cyan-300">{progressPct}%</span>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-150"
                  style={{ width: `${Math.max(3, progressPct)}%` }}
                />
              </div>
              {progressMsg && (
                <p className="mt-2 truncate font-mono text-[11px] text-zinc-400" title={progressMsg}>
                  {progressMsg}
                </p>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800/80 pt-4">
            <button
              type="button"
              disabled={extracting || browsing}
              onClick={() => {
                onClose();
                onFallbackBrowserUpload();
              }}
              className="inline-flex items-center gap-1.5 text-[11px] font-medium text-zinc-400 underline-offset-2 transition hover:text-cyan-300 hover:underline disabled:opacity-40"
            >
              <Upload className="h-3.5 w-3.5" />
              {t('archive.importUploadFallback')}
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={extracting}
                onClick={onClose}
                className="rounded-xl border border-zinc-800 bg-zinc-900 px-4 py-2 text-xs font-semibold text-zinc-300 transition hover:bg-zinc-800 disabled:opacity-40"
              >
                {t('archive.cancel')}
              </button>
              <button
                type="submit"
                disabled={extracting || !archivePath.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-4 py-2 text-xs font-bold text-zinc-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {extracting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <FolderOpen className="h-4 w-4" />
                )}
                {extracting ? `${progressPct}%` : t('archive.importStart')}
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
};
