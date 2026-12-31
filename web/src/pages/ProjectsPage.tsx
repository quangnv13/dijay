import React, { useRef, useState } from 'react';
import {
  ArrowRight,
  Clock,
  Disc3,
  Download,
  ExternalLink,
  FolderPlus,
  ListMusic,
  Loader2,
  Play,
  Radio,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
} from 'lucide-react';
import { ArchiveExportModal } from '../components/ArchiveExportModal';
import { ArchiveImportModal } from '../components/ArchiveImportModal';
import { LanguageSwitcher, useI18n } from '../i18n';
import { formatDateTime } from '../i18n/translations';
import type { ProjectSummary } from '../types/dijay';

interface ImportProgressState {
  fileName: string;
  phase: 'uploading' | 'extracting';
  loaded: number;
  total: number;
  pct: number;
}

interface Props {
  projects: ProjectSummary[];
  loading: boolean;
  errorMsg: string | null;
  importProgress: ImportProgressState | null;
  onCreateProject: (name: string) => Promise<void>;
  onImportArchive: (file: File) => Promise<void>;
  onProjectImported: (projectName: string) => Promise<void>;
  onDeleteProject: (slug: string) => Promise<void>;
  onSelectStudio: (slug: string) => void;
  onSelectLive: (slug: string) => void;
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

export const ProjectsPage: React.FC<Props> = ({
  projects,
  loading,
  errorMsg,
  importProgress,
  onCreateProject,
  onImportArchive,
  onProjectImported,
  onDeleteProject,
  onSelectStudio,
  onSelectLive,
}) => {
  const { lang, t } = useI18n();
  const [newName, setNewName] = useState('');
  const [creating, setCreating] = useState(false);
  const [importing, setImporting] = useState(false);
  const [showImportModal, setShowImportModal] = useState(false);
  const [exportProjectName, setExportProjectName] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await onDeleteProject(deleteTarget);
      setDeleteTarget(null);
    } finally {
      setDeleting(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed) return;
    setCreating(true);
    try {
      await onCreateProject(trimmed);
      setNewName('');
    } finally {
      setCreating(false);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setImporting(true);
    try {
      await onImportArchive(file);
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Ambient top glow */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-80 bg-gradient-to-b from-cyan-500/10 via-fuchsia-500/5 to-transparent blur-3xl" />

      <header className="relative border-b border-zinc-800/80 bg-zinc-950/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-5 sm:px-6">
          <div className="flex items-center gap-3.5">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-400 via-emerald-400 to-fuchsia-500 text-zinc-950 shadow-lg shadow-cyan-500/25">
              <Disc3 className="h-6 w-6 animate-[spin_8s_linear_infinite]" />
            </div>
            <div>
              <h1 className="text-xl font-black tracking-tight text-zinc-100">
                dijay <span className="text-cyan-400">Studio</span>
              </h1>
              <p className="text-xs text-zinc-400">{t('projects.tagline')}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <form onSubmit={handleSubmit} className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <input
                  type="text"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder={t('projects.newPlaceholder')}
                  className="w-56 rounded-xl border border-zinc-800 bg-zinc-900/90 px-3.5 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>
              <button
                type="submit"
                disabled={creating || !newName.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-4 py-2 text-sm font-bold text-zinc-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <FolderPlus className="h-4 w-4" />
                {creating ? t('projects.creating') : t('projects.createSet')}
              </button>
            </form>

            <input
              ref={fileInputRef}
              type="file"
              accept=".zip,application/zip"
              onChange={(e) => void handleFileChange(e)}
              className="hidden"
            />
            <button
              type="button"
              disabled={importing}
              onClick={() => setShowImportModal(true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700/80 bg-zinc-900/90 px-3.5 py-2 text-sm font-semibold text-zinc-200 transition hover:border-cyan-500/60 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Upload className="h-4 w-4 text-cyan-400" />
              {importing ? t('projects.importingZip') : t('projects.importZip')}
            </button>

            <LanguageSwitcher />
          </div>
        </div>
      </header>

      <main className="relative mx-auto max-w-7xl px-4 py-8 sm:px-6">
        {errorMsg && (
          <div className="mb-6 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-sm text-rose-300">
            {errorMsg}
          </div>
        )}

        {importProgress && (
          <div className="mb-6 rounded-2xl border border-cyan-500/40 bg-cyan-500/10 p-4">
            <div className="flex items-center justify-between gap-3 text-xs font-semibold text-cyan-200">
              <span className="inline-flex items-center gap-2 truncate">
                <Loader2 className="h-4 w-4 shrink-0 animate-spin text-cyan-400" />
                <span className="truncate">
                  {importProgress.phase === 'extracting'
                    ? t('projects.importExtracting', { name: importProgress.fileName })
                    : t('projects.importUploading', {
                        name: importProgress.fileName,
                        pct: importProgress.pct,
                        loaded: formatBytes(importProgress.loaded),
                        total: formatBytes(importProgress.total),
                      })}
                </span>
              </span>
              <span className="shrink-0 font-mono text-cyan-300">{importProgress.pct}%</span>
            </div>
            <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-zinc-900">
              <div
                className={`h-full rounded-full transition-all duration-150 ${
                  importProgress.phase === 'extracting'
                    ? 'animate-pulse bg-gradient-to-r from-emerald-400 to-cyan-400'
                    : 'bg-gradient-to-r from-cyan-400 to-fuchsia-400'
                }`}
                style={{ width: `${Math.max(4, importProgress.pct)}%` }}
              />
            </div>
          </div>
        )}

        <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              <Radio className="h-3.5 w-3.5" />
              {t('projects.badgeCount', { count: projects.length })}
            </div>
            <h2 className="mt-2 text-2xl font-bold tracking-tight text-zinc-100">
              {t('projects.heading')}
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              {t('projects.routeHintPrefix')}{' '}
              <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-xs text-cyan-300">/slug</code>{' '}
              {t('projects.routeHintMiddle')}{' '}
              <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-xs text-fuchsia-300">/slug/play</code>{' '}
              {t('projects.routeHintSuffix')}
            </p>
          </div>
        </div>

        {loading && projects.length === 0 ? (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {[0, 1, 2].map((i) => (
              <div
                key={i}
                className="h-52 animate-pulse rounded-2xl border border-zinc-800/80 bg-zinc-900/40"
              />
            ))}
          </div>
        ) : projects.length === 0 ? (
          <div className="rounded-3xl border border-dashed border-zinc-800 bg-zinc-900/40 p-14 text-center">
            <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-zinc-900 text-cyan-400">
              <Disc3 className="h-7 w-7" />
            </div>
            <h3 className="mt-4 text-lg font-bold text-zinc-100">{t('projects.emptyTitle')}</h3>
            <p className="mx-auto mt-2 max-w-md text-sm text-zinc-400">
              {t('projects.emptyDescPrefix')}{' '}
              <code className="text-cyan-300">club_party_set</code>
              {t('projects.emptyDescMiddle')}{' '}
              <strong>{t('projects.createSet')}</strong> {t('projects.emptyDescSuffix')}
            </p>
          </div>
        ) : (
          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {projects.map((p) => {
              const hasExport = Boolean(p.last_export);
              const slugUrl = `/${encodeURIComponent(p.project_name)}`;
              const liveUrl = `/${encodeURIComponent(p.project_name)}/play`;

              return (
                <div
                  key={p.project_name}
                  className="group relative flex flex-col justify-between overflow-hidden rounded-2xl border border-zinc-800/90 bg-zinc-900/60 p-5 transition duration-200 hover:border-cyan-500/50 hover:bg-zinc-900/90 hover:shadow-xl hover:shadow-cyan-500/10"
                >
                  {/* Top accent bar */}
                  <div className="absolute inset-x-0 top-0 h-0.5 bg-gradient-to-r from-cyan-500/0 via-cyan-400/70 to-fuchsia-500/0 opacity-0 transition group-hover:opacity-100" />

                  <div
                    role="button"
                    tabIndex={0}
                    onClick={() => onSelectStudio(p.project_name)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onSelectStudio(p.project_name);
                      }
                    }}
                    className="cursor-pointer focus:outline-none"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="truncate text-lg font-bold tracking-tight text-zinc-100 group-hover:text-cyan-300">
                            {p.project_name}
                          </span>
                        </div>
                        <div className="mt-0.5 font-mono text-[11px] text-zinc-500">{slugUrl}</div>
                      </div>

                      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-zinc-800 bg-zinc-950/80 text-cyan-400 transition group-hover:border-cyan-500/40 group-hover:scale-105">
                        <Disc3 className="h-5 w-5" />
                      </div>
                    </div>

                    {/* Status badges */}
                    <div className="mt-4 flex flex-wrap gap-2">
                      <span className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950/80 px-2.5 py-1 text-xs font-medium text-zinc-300">
                        <ListMusic className="h-3.5 w-3.5 text-cyan-400" />
                        {t('projects.tracks', { count: p.track_count })}
                      </span>

                      {p.has_mix_plan ? (
                        <span className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300">
                          <Sparkles className="h-3.5 w-3.5" />
                          {t('projects.mixPlanReady')}
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950/60 px-2.5 py-1 text-xs text-zinc-500">
                          {t('projects.noMixPlan')}
                        </span>
                      )}

                      {hasExport && p.last_export && (
                        <span className="inline-flex items-center gap-1 rounded-lg border border-fuchsia-500/35 bg-fuchsia-500/15 px-2.5 py-1 text-xs font-semibold text-fuchsia-200">
                          <Volume2 className="h-3.5 w-3.5 text-fuchsia-400" />
                          {p.last_export.profile === 'pa_club'
                            ? t('projects.profilePaClub')
                            : t('projects.profileStreaming')}{' '}
                          {p.last_export.integrated_lufs.toFixed(1)} LUFS
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="mt-4 flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5 text-[11px] text-zinc-500">
                      <Clock className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate">
                        {t('projects.updated', { date: formatDateTime(p.updated_at, lang) })}
                      </span>
                    </div>

                    <button
                      type="button"
                      onClick={() => onSelectLive(p.project_name)}
                      title={t('projects.liveDeck')}
                      aria-label={t('projects.liveDeck')}
                      className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl transition ${
                        hasExport
                          ? 'bg-gradient-to-r from-fuchsia-500 via-purple-500 to-cyan-500 text-white shadow-lg shadow-fuchsia-500/20 hover:brightness-110'
                          : 'border border-zinc-800 bg-zinc-900 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                      }`}
                    >
                      <Play className="h-3.5 w-3.5 fill-current" />
                    </button>
                  </div>

                  {/* Action footer */}
                  <div className="mt-4 flex items-center gap-2 border-t border-zinc-800/80 pt-4">
                    <button
                      type="button"
                      onClick={() => onSelectStudio(p.project_name)}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-xl border border-zinc-700/80 bg-zinc-950/80 px-3 py-2 text-xs font-semibold text-zinc-200 transition hover:border-cyan-500/60 hover:text-cyan-200"
                    >
                      <Sliders className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                      {t('projects.openStudio')}
                      <ArrowRight className="h-3.5 w-3.5 shrink-0" />
                    </button>

                    <button
                      type="button"
                      onClick={() => setExportProjectName(p.project_name)}
                      title={t('projects.exportZipTooltip')}
                      className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-zinc-800 bg-zinc-950/80 text-zinc-400 transition hover:border-cyan-500/50 hover:text-cyan-300"
                    >
                      <Download className="h-3.5 w-3.5" />
                    </button>

                    <button
                      type="button"
                      onClick={() => setDeleteTarget(p.project_name)}
                      title={t('projects.deleteTooltip')}
                      className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-zinc-800 bg-zinc-950/80 text-zinc-400 transition hover:border-rose-500/50 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>

                    <a
                      href={liveUrl}
                      target="_blank"
                      rel="noreferrer"
                      title={t('projects.liveDeckTooltip')}
                      className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-zinc-800 bg-zinc-950/80 text-zinc-400 transition hover:border-fuchsia-500/50 hover:text-fuchsia-300"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </main>

      {showImportModal && (
        <ArchiveImportModal
          onClose={() => setShowImportModal(false)}
          onImported={onProjectImported}
          onFallbackBrowserUpload={() => fileInputRef.current?.click()}
        />
      )}

      {exportProjectName && (
        <ArchiveExportModal
          projectName={exportProjectName}
          onClose={() => setExportProjectName(null)}
        />
      )}

      {deleteTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
          onClick={() => {
            if (!deleting) setDeleteTarget(null);
          }}
        >
          <div
            className="w-full max-w-md rounded-2xl border border-rose-500/30 bg-zinc-950 p-6 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-rose-500/15 text-rose-400">
                <Trash2 className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-base font-bold text-zinc-100">
                  {t('projects.deleteTitle', { name: deleteTarget })}
                </h3>
                <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">
                  {t('projects.deleteDesc')}
                </p>
              </div>
            </div>
            <div className="mt-6 flex items-center justify-end gap-2.5">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDeleteTarget(null)}
                className="rounded-xl border border-zinc-800 bg-zinc-900 px-4 py-2 text-xs font-semibold text-zinc-300 transition hover:bg-zinc-800 disabled:opacity-40"
              >
                {t('archive.cancel')}
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={() => void handleConfirmDelete()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-rose-500 px-4 py-2 text-xs font-bold text-white transition hover:bg-rose-400 disabled:opacity-50"
              >
                {deleting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5" />
                )}
                {deleting ? t('projects.deleting') : t('projects.deleteConfirm')}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
