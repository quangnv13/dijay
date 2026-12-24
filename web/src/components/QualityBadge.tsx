import React from 'react';
import { useI18n } from '../i18n';
import type { TrackAudit } from '../types/dijay';

interface Props {
  audit: TrackAudit | null;
}

export const QualityBadge: React.FC<Props> = ({ audit }) => {
  const { t } = useI18n();

  if (!audit) {
    return (
      <span className="inline-flex items-center rounded-full bg-zinc-800 px-2.5 py-0.5 text-xs font-medium text-zinc-400">
        {t('quality.notAudited')}
      </span>
    );
  }

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {audit.source_tier === 'lossless_verified' && (
        <span className="inline-flex items-center rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/30">
          {t('quality.lossless')}
        </span>
      )}
      {audit.source_tier === 'high_320_verified' && (
        <span className="inline-flex items-center rounded-full bg-sky-500/15 px-2.5 py-0.5 text-xs font-semibold text-sky-300 ring-1 ring-sky-500/30">
          {t('quality.high320')}
        </span>
      )}
      {audit.source_tier === 'lossy_stream' && (
        <span className="inline-flex items-center rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-semibold text-amber-300 ring-1 ring-amber-500/30">
          {t('quality.lossyApollo')}
        </span>
      )}

      {audit.warning_clipping && (
        <span className="inline-flex items-center rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-semibold text-rose-300 ring-1 ring-rose-500/30">
          {t('quality.clipping', {
            peak:
              audit.true_peak_dbtp >= 0
                ? `+${audit.true_peak_dbtp.toFixed(1)}`
                : audit.true_peak_dbtp.toFixed(1),
          })}
        </span>
      )}

      {(audit.warning_fake_lossless || audit.warning_fake_320) && (
        <span className="inline-flex items-center rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-semibold text-rose-300 ring-1 ring-rose-500/30">
          {t('quality.fakeHq')}
        </span>
      )}
    </div>
  );
};
