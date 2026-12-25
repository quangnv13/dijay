import React, { useCallback, useEffect, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  FileAudio,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  getExportStatus,
  triggerExportJob,
  uploadReferenceWav,
} from '../api/client';
import { normalizeProgress, watchJobWs } from '../api/ws';
import { AbComparisonPlayer } from '../components/AbComparisonPlayer';
import { useI18n } from '../i18n';
import type { ExportStatusPayload, MasteringProfile } from '../types/dijay';

interface Props {
  projectName: string;
  syncRevision?: number;
}

export const MasterExportPage: React.FC<Props> = ({ projectName, syncRevision = 0 }) => {
  const { t } = useI18n();
  const [profile, setProfile] = useState<MasteringProfile>('pa_club');
  const [referencePath, setReferencePath] = useState<string | null>(null);
  const [referenceName, setReferenceName] = useState<string | null>(null);
  const [blend, setBlend] = useState(0.45);
  const [mp3, setMp3] = useState(false);
  const [ab, setAb] = useState(true);

  const [statusData, setStatusData] = useState<ExportStatusPayload | null>(null);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stageMsg, setStageMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [abCacheKey, setAbCacheKey] = useState<number>(Date.now());

  const loadExports = useCallback(async () => {
    try {
      const data = await getExportStatus(projectName);
      setStatusData(data);
    } catch {
      setStatusData(null);
    }
  }, [projectName]);

  useEffect(() => {
    void loadExports();
  }, [loadExports]);

  useEffect(() => {
    if (syncRevision > 0) {
      setAbCacheKey(Date.now());
      void loadExports();
    }
  }, [syncRevision, loadExports]);

  const handleUploadReference = async (file: File | undefined) => {
    if (!file) return;
    setErrorMsg(null);
    try {
      const res = await uploadReferenceWav(projectName, file);
      setReferencePath(res.reference_path);
      setReferenceName(res.filename);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExport = async () => {
    setRunning(true);
    setErrorMsg(null);
    setProgress(5);
    setStageMsg(t('master.statusPreparing'));

    try {
      const job = await triggerExportJob(projectName, {
        profile,
        reference: referencePath,
        blend: referencePath ? blend : null,
        mp3,
        ab,
      });

      await watchJobWs(job.ws_url, (ev) => {
        if (typeof ev.progress === 'number') setProgress(normalizeProgress(ev.progress));
        if (ev.message) setStageMsg(ev.message);
      });

      setStageMsg(t('master.statusDone'));
      setAbCacheKey(Date.now());
      await loadExports();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const handleCopyTracklist = async () => {
    if (!statusData?.tracklist_text) return;
    await navigator.clipboard.writeText(statusData.tracklist_text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const hasAbPre = statusData?.files.some((f) => f.filename === 'ab_pre_master_12lufs.wav');
  const hasAbPost = statusData?.files.some((f) => f.filename === 'ab_post_master_12lufs.wav');
  const preAbUrl = hasAbPre
    ? `/api/projects/${encodeURIComponent(projectName)}/exports/ab_pre_master_12lufs.wav`
    : null;
  const postAbUrl = hasAbPost
    ? `/api/projects/${encodeURIComponent(projectName)}/exports/ab_post_master_12lufs.wav`
    : null;

  const downloadArtifacts = (statusData?.files || []).filter((f) =>
    ['set_final_pa.wav', 'set_final_archive.flac', 'set_final.mp3', 'set_final.cue', 'tracklist.txt'].includes(
      f.filename,
    ),
  );

  return (
    <div className="space-y-6">
      {/* Profile & Options Card */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-6 space-y-5">
        <div className="flex items-center gap-2">
          <Sparkles className="h-5 w-5 text-cyan-400" />
          <h2 className="text-base font-semibold text-zinc-100">
            {t('master.title')}
          </h2>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <button
            type="button"
            onClick={() => setProfile('pa_club')}
            className={`rounded-xl border p-4 text-left transition ${
              profile === 'pa_club'
                ? 'border-cyan-500 bg-cyan-500/10'
                : 'border-zinc-800 bg-zinc-950/60 hover:border-zinc-700'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-zinc-100">{t('master.paClubTitle')}</span>
              <span className="rounded bg-cyan-500/20 px-2 py-0.5 font-mono text-xs text-cyan-300">
                -10.0 LUFS / -1.0 dBTP
              </span>
            </div>
            <p className="mt-1.5 text-xs text-zinc-400">
              {t('master.paClubDesc')}
            </p>
          </button>

          <button
            type="button"
            onClick={() => setProfile('youtube')}
            className={`rounded-xl border p-4 text-left transition ${
              profile === 'youtube'
                ? 'border-cyan-500 bg-cyan-500/10'
                : 'border-zinc-800 bg-zinc-950/60 hover:border-zinc-700'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-zinc-100">{t('master.streamingTitle')}</span>
              <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-xs text-emerald-300">
                -14.0 LUFS / -1.0 dBTP
              </span>
            </div>
            <p className="mt-1.5 text-xs text-zinc-400">
              {t('master.streamingDesc')}
            </p>
          </button>
        </div>

        {/* Reference Mastering & Extra Flags */}
        <div className="grid gap-4 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4 md:grid-cols-2">
          <div className="space-y-2">
            <div className="text-xs font-semibold text-zinc-300">
              {t('master.refTitle')}
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-cyan-500/50">
                <Upload className="h-3.5 w-3.5 text-cyan-400" />
                {referenceName ? t('master.refSelected', { name: referenceName }) : t('master.refPlaceholder')}
                <input
                  type="file"
                  accept=".wav,.flac,.aiff,.aif,.mp3"
                  className="hidden"
                  onChange={(e) => void handleUploadReference(e.target.files?.[0])}
                />
              </label>
              {referencePath && (
                <button
                  type="button"
                  onClick={() => {
                    setReferencePath(null);
                    setReferenceName(null);
                  }}
                  className="text-xs text-zinc-400 hover:text-rose-400"
                >
                  {t('master.refClear')}
                </button>
              )}
            </div>
            {referencePath && (
              <label className="flex items-center gap-3 pt-1 text-xs text-zinc-300">
                <span>{t('master.refBlend', { pct: Math.round(blend * 100) })}</span>
                <input
                  type="range"
                  min={0.3}
                  max={0.6}
                  step={0.05}
                  value={blend}
                  onChange={(e) => setBlend(Number(e.target.value))}
                  className="accent-cyan-500"
                />
              </label>
            )}
          </div>

          <div className="flex flex-col justify-center gap-2.5 text-xs text-zinc-200">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={ab}
                onChange={(e) => setAb(e.target.checked)}
                className="rounded border-zinc-700 bg-zinc-950 text-cyan-500"
              />
              <span>{t('master.optAb')}</span>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={mp3}
                onChange={(e) => setMp3(e.target.checked)}
                className="rounded border-zinc-700 bg-zinc-950 text-cyan-500"
              />
              <span>{t('master.optMp3')}</span>
            </label>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            disabled={running}
            onClick={() => void handleExport()}
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-5 py-2.5 text-sm font-bold text-zinc-950 transition hover:bg-cyan-400 disabled:opacity-40"
          >
            <FileAudio className="h-4 w-4" />
            {running ? t('master.exporting') : t('master.exportBtn')}
          </button>

          {statusData?.manifest && (
            <div className="text-xs text-zinc-400">
              {t('master.lastExport')}{' '}
              <strong className="text-emerald-300">
                {statusData.manifest.integrated_lufs.toFixed(2)} LUFS / {statusData.manifest.true_peak_dbtp.toFixed(2)} dBTP
              </strong>{' '}
              ({statusData.manifest.profile === 'pa_club' ? t('projects.profilePaClub') : t('projects.profileStreaming')})
            </div>
          )}
        </div>

        {(running || stageMsg || errorMsg) && (
          <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3.5">
            {stageMsg && (
              <div className="flex items-center justify-between text-xs text-zinc-200">
                <span>{stageMsg}</span>
                <span className="font-mono text-cyan-400">{progress}%</span>
              </div>
            )}
            {running && (
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                <div className="h-full bg-cyan-500 transition-all duration-300" style={{ width: `${progress}%` }} />
              </div>
            )}
            {errorMsg && <div className="mt-2 text-xs text-rose-400">{errorMsg}</div>}
          </div>
        )}
      </div>

      {/* A/B Fair Comparison Player */}
      <AbComparisonPlayer preUrl={preAbUrl} postUrl={postAbUrl} cacheKey={abCacheKey} />

      {/* Downloads & Tracklist */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
          <h3 className="mb-3 text-sm font-semibold text-zinc-100">{t('master.downloadsTitle')}</h3>
          {downloadArtifacts.length === 0 ? (
            <p className="text-xs text-zinc-500">{t('master.noDownloads')}</p>
          ) : (
            <div className="space-y-2">
              {downloadArtifacts.map((f) => (
                <a
                  key={f.filename}
                  href={`${f.url}?download=1`}
                  download={f.filename}
                  className="flex items-center justify-between rounded-xl border border-zinc-800 bg-zinc-950 px-4 py-2.5 text-xs transition hover:border-cyan-500/60"
                >
                  <div>
                    <div className="font-mono font-semibold text-zinc-100">{f.filename}</div>
                    <div className="text-[11px] text-zinc-500">
                      {(f.size_bytes / (1024 * 1024)).toFixed(2)} MB
                    </div>
                  </div>
                  <span className="inline-flex items-center gap-1 rounded-lg bg-cyan-500/15 px-2.5 py-1 font-semibold text-cyan-300">
                    <Download className="h-3.5 w-3.5" />
                    {t('master.downloadBtn')}
                  </span>
                </a>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-zinc-100">{t('master.tracklistTitle')}</h3>
            {statusData?.tracklist_text && (
              <button
                type="button"
                onClick={() => void handleCopyTracklist()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1 text-xs font-medium text-zinc-200 hover:border-cyan-500/60"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? t('master.copied') : t('master.copyTracklist')}
              </button>
            )}
          </div>
          {statusData?.tracklist_text ? (
            <pre className="max-h-64 overflow-y-auto whitespace-pre-wrap rounded-xl border border-zinc-800 bg-zinc-950 p-3.5 font-mono text-xs text-zinc-200">
              {statusData.tracklist_text}
            </pre>
          ) : (
            <p className="text-xs text-zinc-500">{t('master.noTracklist')}</p>
          )}
        </div>
      </div>
    </div>
  );
};
