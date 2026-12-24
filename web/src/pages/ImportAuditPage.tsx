import React, { useState } from 'react';
import {
  UploadCloud,
  Link2,
  Image as ImageIcon,
  Trash2,
  ExternalLink,
  HardDrive,
} from 'lucide-react';
import { addTrackSources, deleteTrack, uploadTrackFiles } from '../api/client';
import { normalizeProgress, watchJobWs } from '../api/ws';
import { QualityBadge } from '../components/QualityBadge';
import { CamelotPill } from '../components/CamelotPill';
import { SpectrogramModal } from '../components/SpectrogramModal';
import { useI18n } from '../i18n';
import { localizeIngestError } from '../i18n/translations';
import type { TrackView } from '../types/dijay';

interface Props {
  projectName: string;
  tracks: TrackView[];
  onRefresh: () => Promise<void>;
  onNextStep: () => void;
}

const ACCEPTED_EXTS = '.wav,.flac,.aiff,.aif,.mp3';

export const ImportAuditPage: React.FC<Props> = ({
  projectName,
  tracks,
  onRefresh,
  onNextStep,
}) => {
  const { lang, t } = useI18n();
  const [urlsText, setUrlsText] = useState('');
  const [cookiesBrowser, setCookiesBrowser] = useState<string>('');
  const [forceApollo, setForceApollo] = useState(false);
  const [softDeclip, setSoftDeclip] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [statusText, setStatusText] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [specModal, setSpecModal] = useState<{ title: string; url: string } | null>(null);

  const handleIngestUrls = async (e: React.FormEvent) => {
    e.preventDefault();
    const sources = urlsText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (sources.length === 0) return;

    setBusy(true);
    setErrorMsg(null);
    setProgressPct(5);
    setStatusText(t('import.statusIngesting', { count: sources.length }));

    try {
      const job = await addTrackSources(projectName, {
        sources,
        cookies_from_browser: cookiesBrowser || null,
        force_apollo: forceApollo,
        soft_declip: softDeclip,
        audit: true,
        decode: true,
      });
      await watchJobWs(job.ws_url, (ev) => {
        if (typeof ev.progress === 'number') setProgressPct(normalizeProgress(ev.progress));
        if (ev.message) setStatusText(ev.message);
      });
      setUrlsText('');
      setStatusText(t('import.statusIngested'));
      await onRefresh();
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      setErrorMsg(localizeIngestError(raw, lang));
      setStatusText(null);
    } finally {
      setBusy(false);
    }
  };

  const handleFilesUpload = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    setBusy(true);
    setErrorMsg(null);
    setProgressPct(5);
    setStatusText(t('import.statusUploading', { count: files.length }));

    try {
      const job = await uploadTrackFiles(projectName, files, {
        force_apollo: forceApollo,
        soft_declip: softDeclip,
      });
      await watchJobWs(job.ws_url, (ev) => {
        if (typeof ev.progress === 'number') setProgressPct(normalizeProgress(ev.progress));
        if (ev.message) setStatusText(ev.message);
      });
      setStatusText(t('import.statusUploaded'));
      await onRefresh();
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      setErrorMsg(localizeIngestError(raw, lang));
      setStatusText(null);
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (trackId: string) => {
    setErrorMsg(null);
    try {
      await deleteTrack(projectName, trackId);
      await onRefresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const renderSourceIcon = (type: TrackView['meta']['source_type']) => {
    if (type !== 'local') {
      return (
        <span title={t('import.remoteSourceTitle')}>
          <Link2 className="h-4 w-4 text-cyan-400" />
        </span>
      );
    }
    return (
      <span title={t('import.localSourceTitle')}>
        <HardDrive className="h-4 w-4 text-emerald-400" />
      </span>
    );
  };

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Generic Music Links Input Card */}
        <form
          onSubmit={handleIngestUrls}
          className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5"
        >
          <div className="mb-3 flex items-center gap-2">
            <Link2 className="h-5 w-5 text-cyan-400" />
            <h2 className="text-base font-semibold text-zinc-100">
              {t('import.linksTitle')}
            </h2>
          </div>
          <p className="mb-3 text-xs text-zinc-400">{t('import.linksDesc')}</p>
          <textarea
            rows={4}
            value={urlsText}
            onChange={(e) => setUrlsText(e.target.value)}
            aria-label={t('import.linksInputAria')}
            className="w-full rounded-xl border border-zinc-800 bg-zinc-950 p-3 text-sm text-zinc-100 focus:border-cyan-500 focus:outline-none"
          />

          <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-zinc-300">
            <label className="flex items-center gap-2">
              <span className="text-zinc-400">{t('import.cookiesLabel')}</span>
              <select
                value={cookiesBrowser}
                onChange={(e) => setCookiesBrowser(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200"
              >
                <option value="">{t('import.cookiesNone')}</option>
                <option value="chrome">{t('import.cookiesChrome')}</option>
                <option value="firefox">{t('import.cookiesFirefox')}</option>
              </select>
            </label>

            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={forceApollo}
                onChange={(e) => setForceApollo(e.target.checked)}
                className="rounded border-zinc-700 bg-zinc-950 text-cyan-500"
              />
              <span>{t('import.forceApollo')}</span>
            </label>

            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={softDeclip}
                onChange={(e) => setSoftDeclip(e.target.checked)}
                className="rounded border-zinc-700 bg-zinc-950 text-cyan-500"
              />
              <span>{t('import.softDeclip')}</span>
            </label>
          </div>

          <div className="mt-4 flex items-center justify-between">
            <button
              type="submit"
              disabled={busy || !urlsText.trim()}
              className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-zinc-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {busy ? t('import.adding') : t('import.addAndAudit')}
            </button>
            <span className="text-xs text-zinc-500">{t('import.oneUrlPerLine')}</span>
          </div>
        </form>

        {/* Dropzone Upload Card */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            void handleFilesUpload(e.dataTransfer.files);
          }}
          className={`flex flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition ${
            dragActive
              ? 'border-cyan-400 bg-cyan-500/10'
              : 'border-zinc-800 bg-zinc-900/50 hover:border-zinc-700'
          }`}
        >
          <UploadCloud className="mb-3 h-10 w-10 text-cyan-400" />
          <h3 className="text-base font-semibold text-zinc-100">{t('import.dropTitle')}</h3>
          <p className="mt-1 max-w-sm text-xs text-zinc-400">
            {t('import.dropDesc', { exts: ACCEPTED_EXTS.replaceAll(',', ', ') })}
          </p>
          <label className="mt-4 cursor-pointer rounded-xl border border-zinc-700 bg-zinc-800 px-4 py-2 text-xs font-semibold text-zinc-100 transition hover:bg-zinc-700">
            {t('import.chooseFiles')}
            <input
              type="file"
              multiple
              accept={ACCEPTED_EXTS}
              className="hidden"
              disabled={busy}
              onChange={(e) => void handleFilesUpload(e.target.files)}
            />
          </label>
        </div>
      </div>

      {/* Live Job Bar */}
      {(busy || statusText || errorMsg) && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/80 p-4">
          {statusText && (
            <div className="flex items-center justify-between text-xs text-zinc-200">
              <span>{statusText}</span>
              <span className="font-mono text-cyan-400">{progressPct}%</span>
            </div>
          )}
          {busy && (
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full bg-cyan-500 transition-all duration-300"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          )}
          {errorMsg && (
            <div role="alert" className="mt-2 text-xs text-rose-400">
              {t('import.errorPrefix', { msg: localizeIngestError(errorMsg, lang) })}
            </div>
          )}
        </div>
      )}

      {/* Forensic Audit Table */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/70">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-zinc-100">
              {t('import.tableTitle', { count: tracks.length })}
            </h2>
            <p className="text-xs text-zinc-400">{t('import.tableDesc')}</p>
          </div>
          {tracks.length > 0 && (
            <button
              type="button"
              onClick={onNextStep}
              className="rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400"
            >
              {t('import.nextAi')}
            </button>
          )}
        </div>

        {tracks.length === 0 ? (
          <div className="p-10 text-center text-sm text-zinc-500">
            {t('import.emptyTable', { project: projectName })}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-800 bg-zinc-950/60 text-zinc-400">
                <tr>
                  <th className="px-4 py-3 font-medium">{t('import.colTrack')}</th>
                  <th className="px-4 py-3 font-medium">{t('import.colCodec')}</th>
                  <th className="px-4 py-3 font-medium">{t('import.colQuality')}</th>
                  <th className="px-4 py-3 font-medium">{t('import.colLoudness')}</th>
                  <th className="px-4 py-3 font-medium">{t('import.colBpmKey')}</th>
                  <th className="px-4 py-3 text-right font-medium">{t('import.colActions')}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {tracks.map((tItem) => (
                  <tr key={tItem.track_id} className="hover:bg-zinc-800/30">
                    <td className="px-4 py-3">
                      <div className="flex items-start gap-2.5">
                        <div className="mt-0.5">{renderSourceIcon(tItem.meta.source_type)}</div>
                        <div>
                          <div className="font-semibold text-zinc-100">{tItem.title}</div>
                          <div className="font-mono text-[11px] text-zinc-500">{tItem.track_id}</div>
                          {tItem.meta.detected_external_download_links.length > 0 && (
                            <div className="mt-1 flex flex-wrap gap-1.5">
                              {tItem.meta.detected_external_download_links.map((link, idx) => (
                                <a
                                  key={idx}
                                  href={link}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="inline-flex items-center gap-1 rounded bg-cyan-500/10 px-1.5 py-0.5 text-[10px] font-medium text-cyan-300 ring-1 ring-cyan-500/30 hover:bg-cyan-500/20"
                                >
                                  <ExternalLink className="h-3 w-3" />
                                  {t('import.externalLink')}
                                </a>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-300">
                      {tItem.audit ? (
                        <div>
                          <div>
                            {tItem.audit.codec.toUpperCase()}{' '}
                            {tItem.audit.format_id ? `(${tItem.audit.format_id})` : ''}
                          </div>
                          <div className="text-[11px] text-zinc-500">
                            {Math.round(tItem.audit.bitrate_kbps)} kbps •{' '}
                            {(tItem.audit.spectral_cutoff_hz / 1000).toFixed(1)} kHz
                          </div>
                        </div>
                      ) : (
                        <span className="text-zinc-500">{tItem.meta.original_ext}</span>
                      )}
                    </td>
                    <td className="px-4 py-3">
                      <QualityBadge audit={tItem.audit} />
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-300">
                      {tItem.audit ? (
                        <div>
                          <div>{tItem.audit.integrated_lufs.toFixed(1)} LUFS</div>
                          <div className="text-[11px] text-zinc-400">
                            {tItem.audit.true_peak_dbtp >= 0
                              ? `+${tItem.audit.true_peak_dbtp.toFixed(2)}`
                              : tItem.audit.true_peak_dbtp.toFixed(2)}{' '}
                            →{' '}
                            <span className="text-emerald-400">
                              {tItem.audit.decoded_true_peak_dbtp !== null
                                ? `${tItem.audit.decoded_true_peak_dbtp.toFixed(2)} dBTP`
                                : '—'}
                            </span>
                          </div>
                        </div>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {tItem.bpm ? (
                          <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono font-semibold text-cyan-300">
                            {tItem.bpm.toFixed(1)}
                          </span>
                        ) : (
                          <span className="text-zinc-500">—</span>
                        )}
                        <CamelotPill camelot={tItem.camelot} musicalKey={tItem.musical_key} />
                      </div>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        {tItem.spectrogram_url && (
                          <button
                            type="button"
                            onClick={() =>
                              setSpecModal({ title: tItem.title, url: tItem.spectrogram_url! })
                            }
                            className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-200 hover:border-cyan-500/60 hover:text-cyan-300"
                          >
                            <ImageIcon className="h-3.5 w-3.5" />
                            {t('import.spectrogram')}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void handleDelete(tItem.track_id)}
                          title={t('import.deleteTrackTitle')}
                          className="rounded-lg p-1.5 text-zinc-500 hover:bg-rose-500/15 hover:text-rose-400"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <SpectrogramModal
        title={specModal?.title || ''}
        imageUrl={specModal?.url || null}
        onClose={() => setSpecModal(null)}
      />
    </div>
  );
};
