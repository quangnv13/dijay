import React from 'react';
import { X, CheckCircle2, AlertTriangle } from 'lucide-react';
import { useI18n } from '../i18n';
import type { TransitionQCResult } from '../types/dijay';

interface Props {
  title: string;
  qc: TransitionQCResult | null;
  plotUrl: string | null;
  onClose: () => void;
}

export const QcPlotModal: React.FC<Props> = ({ title, qc, plotUrl, onClose }) => {
  const { t } = useI18n();
  if (!plotUrl && !qc) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl rounded-2xl border border-zinc-800 bg-zinc-900 p-5 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-center justify-between border-b border-zinc-800 pb-3">
          <div className="flex items-center gap-3">
            <h3 className="text-base font-semibold text-zinc-100">
              {t('qc.reportTitle', { title })}
            </h3>
            {qc && (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  qc.passed
                    ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                    : 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30'
                }`}
              >
                {qc.passed ? <CheckCircle2 className="h-3.5 w-3.5" /> : <AlertTriangle className="h-3.5 w-3.5" />}
                {qc.passed ? t('qc.passed') : t('qc.warning')}
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {qc && (
          <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3">
              <div className="text-xs text-zinc-400">Beat Offset</div>
              <div className="mt-1 text-lg font-bold text-cyan-300">{qc.beat_offset_ms.toFixed(2)} ms</div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3">
              <div className="text-xs text-zinc-400">Bass Clash</div>
              <div className="mt-1 text-lg font-bold text-zinc-100">{qc.bass_clash_db.toFixed(2)} dB</div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3">
              <div className="text-xs text-zinc-400">Vocal Clash</div>
              <div className="mt-1 text-lg font-bold text-zinc-100">{qc.vocal_clash_score.toFixed(2)}</div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3">
              <div className="text-xs text-zinc-400">Energy Dip</div>
              <div className="mt-1 text-lg font-bold text-zinc-100">{qc.energy_dip_db.toFixed(2)} dB</div>
            </div>
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3">
              <div className="text-xs text-zinc-400">True Peak</div>
              <div className="mt-1 text-lg font-bold text-emerald-300">{qc.true_peak_dbtp.toFixed(2)} dBTP</div>
            </div>
          </div>
        )}

        {qc && qc.issues.length > 0 && (
          <div className="mb-4 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
            <div className="font-semibold">{t('qc.issuesTitle')}</div>
            <ul className="mt-1 list-disc pl-5">
              {qc.issues.map((issue, i) => (
                <li key={i}>{issue}</li>
              ))}
            </ul>
          </div>
        )}

        {plotUrl ? (
          <div className="overflow-hidden rounded-xl border border-zinc-800 bg-black">
            <img src={plotUrl} alt={`QC plot ${title}`} className="h-auto w-full object-contain" />
          </div>
        ) : (
          <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-8 text-center text-sm text-zinc-400">
            {t('qc.noPlot')}
          </div>
        )}
      </div>
    </div>
  );
};
