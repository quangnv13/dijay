import React from 'react';
import { X } from 'lucide-react';
import { useI18n } from '../i18n';

interface Props {
  title: string;
  imageUrl: string | null;
  onClose: () => void;
}

export const SpectrogramModal: React.FC<Props> = ({ title, imageUrl, onClose }) => {
  const { t } = useI18n();
  if (!imageUrl) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl rounded-2xl border border-zinc-800 bg-zinc-900 p-4 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between border-b border-zinc-800 pb-3">
          <div>
            <h3 className="text-base font-semibold text-zinc-100">
              {t('spec.title', { title })}
            </h3>
            <p className="text-xs text-zinc-400">{t('spec.desc')}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>
        <div className="overflow-hidden rounded-xl border border-zinc-800 bg-black">
          <img src={imageUrl} alt={`Spectrogram ${title}`} className="h-auto w-full object-contain" />
        </div>
      </div>
    </div>
  );
};
