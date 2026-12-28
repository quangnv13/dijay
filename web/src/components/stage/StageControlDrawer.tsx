import React, { useRef } from 'react';
import {
  Eye,
  EyeOff,
  Grid,
  Image as ImageIcon,
  Layers,
  Maximize2,
  Mic,
  Minimize2,
  Monitor,
  Palette,
  Radio,
  Sparkles,
  Trash2,
  Upload,
  X,
  Zap,
} from 'lucide-react';
import { LanguageSwitcher, useI18n } from '../../i18n';
import { STAGE_PALETTES } from '../../stage/palettes';
import {
  LAYOUT_PRESET_ZONES,
  STAGE_STYLE_LIST,
  type StageAlignY,
  type StageAspectPreset,
  type StageAudioSource,
  type StageConfig,
  type StageLayoutPreset,
  type StageLogoPlacement,
  type StageZoneRect,
} from '../../stage/types';

interface Props {
  open: boolean;
  onClose: () => void;
  config: StageConfig;
  onUpdateConfig: (patch: Partial<StageConfig>) => void;
  logoUrl: string | null;
  logoUploading: boolean;
  onUploadLogo: (file: File) => void;
  onDeleteLogo: () => void;
  wsConnected: boolean;
  deckOnline: boolean;
  activeProject: string | null;
  micActive: boolean;
  micError: string | null;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
  onTriggerBurst: () => void;
  onStrobeChange: (active: boolean) => void;
}

const ASPECT_PRESETS: Array<{ id: StageAspectPreset; labelKey: string }> = [
  { id: 'fill', labelKey: 'stage.aspect.fill' },
  { id: '16:9', labelKey: 'stage.aspect.16_9' },
  { id: '21:9', labelKey: 'stage.aspect.21_9' },
  { id: '32:9', labelKey: 'stage.aspect.32_9' },
  { id: '3:1', labelKey: 'stage.aspect.3_1' },
  { id: '4:1', labelKey: 'stage.aspect.4_1' },
  { id: 'custom', labelKey: 'stage.aspect.custom' },
];

const ALIGN_Y_OPTIONS: Array<{ id: StageAlignY; labelKey: string }> = [
  { id: 'top', labelKey: 'stage.align.top' },
  { id: 'center', labelKey: 'stage.align.center' },
  { id: 'bottom', labelKey: 'stage.align.bottom' },
];

const LAYOUT_PRESETS: Array<{ id: StageLayoutPreset; labelKey: string }> = [
  { id: 'auditorium_25_50_25', labelKey: 'stage.layout.25_50_25' },
  { id: 'wide_wings_30_40_30', labelKey: 'stage.layout.30_40_30' },
  { id: 'triple_equal', labelKey: 'stage.layout.equal' },
  { id: 'panorama', labelKey: 'stage.layout.panorama' },
  { id: 'custom', labelKey: 'stage.layout.custom' },
];

const LOGO_PLACEMENTS: Array<{ id: StageLogoPlacement; labelKey: string }> = [
  { id: 'center', labelKey: 'stage.logo.center' },
  { id: 'all', labelKey: 'stage.logo.all' },
  { id: 'wings', labelKey: 'stage.logo.wings' },
  { id: 'hidden', labelKey: 'stage.logo.hidden' },
];

export const StageControlDrawer: React.FC<Props> = ({
  open,
  onClose,
  config,
  onUpdateConfig,
  logoUrl,
  logoUploading,
  onUploadLogo,
  onDeleteLogo,
  wsConnected,
  deckOnline,
  activeProject,
  micActive,
  micError,
  isFullscreen,
  onToggleFullscreen,
  onTriggerBurst,
  onStrobeChange,
}) => {
  const { t } = useI18n();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  if (!open) return null;

  const handleLayoutPreset = (preset: StageLayoutPreset) => {
    if (preset === 'custom') {
      onUpdateConfig({ layoutPreset: 'custom' });
      return;
    }
    const zones = LAYOUT_PRESET_ZONES[preset];
    onUpdateConfig({
      layoutPreset: preset,
      zones: {
        left: { ...zones.left },
        center: { ...zones.center },
        right: { ...zones.right },
      },
      gapPct: preset === 'panorama' ? 0 : config.gapPct || 0.6,
    });
  };

  const handleZoneChange = (
    key: 'left' | 'center' | 'right',
    field: keyof StageZoneRect,
    value: number,
  ) => {
    const clamped = Math.max(0, Math.min(100, value));
    onUpdateConfig({
      layoutPreset: 'custom',
      zones: {
        ...config.zones,
        [key]: {
          ...config.zones[key],
          [field]: clamped,
        },
      },
    });
  };

  return (
    <aside
      onClick={(e) => e.stopPropagation()}
      className="fixed right-3 top-3 bottom-3 z-40 flex w-[360px] max-w-[calc(100vw-24px)] flex-col overflow-hidden rounded-2xl border border-zinc-700/80 bg-zinc-950/92 text-zinc-100 shadow-2xl backdrop-blur-xl"
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <Monitor className="h-4 w-4 text-cyan-400" />
          <div>
            <div className="text-xs font-black uppercase tracking-wider text-zinc-100">
              {t('stage.drawerTitle')}
            </div>
            <div className="flex items-center gap-1.5 text-[10px] text-zinc-400">
              <span
                className={`inline-block h-1.5 w-1.5 rounded-full ${
                  deckOnline
                    ? 'bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.9)]'
                    : wsConnected
                    ? 'bg-cyan-400'
                    : 'bg-amber-400'
                }`}
              />
              {deckOnline
                ? t('stage.syncLiveDeck', { project: activeProject || 'Live' })
                : wsConnected
                ? t('stage.syncWaiting')
                : t('stage.syncOffline')}
            </div>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <LanguageSwitcher />
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-zinc-800 bg-zinc-900 p-1.5 text-zinc-400 hover:border-zinc-600 hover:text-zinc-100"
            title="Close (C / Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Quick Action Bar */}
      <div className="grid grid-cols-4 gap-1.5 border-b border-zinc-800/80 bg-zinc-900/50 px-3 py-2">
        <button
          type="button"
          onClick={() => onUpdateConfig({ blackout: !config.blackout })}
          className={`flex flex-col items-center justify-center gap-0.5 rounded-lg border px-2 py-1.5 text-[10px] font-bold transition ${
            config.blackout
              ? 'border-rose-500 bg-rose-500/25 text-rose-200'
              : 'border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-600'
          }`}
        >
          {config.blackout ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
          <span>{t('stage.btnBlackout')}</span>
        </button>

        <button
          type="button"
          onMouseDown={() => onStrobeChange(true)}
          onMouseUp={() => onStrobeChange(false)}
          onMouseLeave={() => onStrobeChange(false)}
          onTouchStart={() => onStrobeChange(true)}
          onTouchEnd={() => onStrobeChange(false)}
          className="flex flex-col items-center justify-center gap-0.5 rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1.5 text-[10px] font-bold text-amber-200 hover:border-amber-400/60 active:bg-amber-400/25"
        >
          <Zap className="h-3.5 w-3.5" />
          <span>{t('stage.btnStrobe')}</span>
        </button>

        <button
          type="button"
          onClick={() => onUpdateConfig({ showCalibration: !config.showCalibration })}
          className={`flex flex-col items-center justify-center gap-0.5 rounded-lg border px-2 py-1.5 text-[10px] font-bold transition ${
            config.showCalibration
              ? 'border-cyan-400 bg-cyan-500/25 text-cyan-200'
              : 'border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-600'
          }`}
        >
          <Grid className="h-3.5 w-3.5" />
          <span>{t('stage.btnGrid')}</span>
        </button>

        <button
          type="button"
          onClick={onToggleFullscreen}
          className="flex flex-col items-center justify-center gap-0.5 rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1.5 text-[10px] font-bold text-zinc-300 hover:border-fuchsia-400/60 hover:text-fuchsia-200"
        >
          {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          <span>{t('stage.btnFs')}</span>
        </button>
      </div>

      {/* Scrollable Sections */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-3 text-xs">
        {/* 1. Audio Source */}
        <section className="space-y-2">
          <div className="flex items-center gap-1.5 text-[10px] font-black uppercase tracking-wider text-zinc-400">
            <Radio className="h-3.5 w-3.5 text-cyan-400" />
            {t('stage.sectionAudio')}
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {(
              [
                { id: 'sync', label: t('stage.audio.sync') },
                { id: 'mic', label: t('stage.audio.mic') },
                { id: 'demo', label: t('stage.audio.demo') },
              ] as Array<{ id: StageAudioSource; label: string }>
            ).map((src) => (
              <button
                key={src.id}
                type="button"
                onClick={() => onUpdateConfig({ audioSource: src.id })}
                className={`inline-flex items-center justify-center gap-1 rounded-lg border px-2 py-1.5 text-[11px] font-bold transition ${
                  config.audioSource === src.id
                    ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                    : 'border-zinc-800 bg-zinc-900/80 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                }`}
              >
                {src.id === 'mic' && <Mic className="h-3 w-3" />}
                {src.label}
              </button>
            ))}
          </div>
          {config.audioSource === 'sync' && (
            <div className="space-y-1 rounded-xl border border-zinc-800/80 bg-zinc-900/50 p-2">
              <div className="flex items-center justify-between text-[10px]">
                <span className="font-bold text-zinc-300">{t('stage.syncOffsetLabel')}</span>
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-cyan-300">
                    {config.syncOffsetMs >= 0 ? `+${config.syncOffsetMs}` : config.syncOffsetMs} ms
                  </span>
                  {config.syncOffsetMs !== 35 && (
                    <button
                      type="button"
                      onClick={() => onUpdateConfig({ syncOffsetMs: 35 })}
                      className="rounded border border-zinc-700 px-1 py-0.2 text-[9px] text-zinc-400 hover:text-zinc-100"
                    >
                      Reset
                    </button>
                  )}
                </div>
              </div>
              <input
                type="range"
                min={-150}
                max={150}
                step={5}
                value={config.syncOffsetMs}
                onChange={(e) => onUpdateConfig({ syncOffsetMs: Number(e.target.value) })}
                className="w-full accent-cyan-400"
              />
              <div className="flex justify-between text-[9px] text-zinc-500">
                <span>{t('stage.syncOffsetLate')}</span>
                <span>{t('stage.syncOffsetEarly')}</span>
              </div>
            </div>
          )}
          {config.audioSource === 'mic' && (
            <div className="text-[10px] text-zinc-400">
              {micError ? (
                <span className="text-rose-400">{micError}</span>
              ) : micActive ? (
                <span className="text-emerald-400">{t('stage.micActive')}</span>
              ) : (
                t('stage.micHint')
              )}
            </div>
          )}
          {config.audioSource === 'demo' && (
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-zinc-400">Demo BPM: {config.demoBpm}</span>
              <input
                type="range"
                min={90}
                max={160}
                value={config.demoBpm}
                onChange={(e) => onUpdateConfig({ demoBpm: Number(e.target.value) })}
                className="w-36 accent-cyan-400"
              />
            </div>
          )}
        </section>

        {/* 2. Visual Styles */}
        <section className="space-y-2 border-t border-zinc-800/80 pt-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-[10px] font-black uppercase tracking-wider text-zinc-400">
              <Sparkles className="h-3.5 w-3.5 text-fuchsia-400" />
              {t('stage.sectionStyle')}
            </div>
            <button
              type="button"
              onClick={onTriggerBurst}
              className="rounded-md border border-fuchsia-500/40 bg-fuchsia-500/15 px-2 py-0.5 text-[10px] font-bold text-fuchsia-200 hover:bg-fuchsia-500/25"
            >
              {t('stage.triggerBurst')}
            </button>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {STAGE_STYLE_LIST.map((item) => {
              const active = config.style === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onUpdateConfig({ style: item.id })}
                  className={`flex items-center justify-between rounded-xl border px-2.5 py-2 text-left text-[11px] font-bold transition ${
                    active
                      ? 'border-fuchsia-400 bg-fuchsia-500/20 text-fuchsia-100 shadow-[0_0_16px_rgba(232,121,249,0.2)]'
                      : 'border-zinc-800 bg-zinc-900/70 text-zinc-300 hover:border-zinc-700'
                  }`}
                >
                  <span className="truncate">{t(`stage.style.${item.id}` as never)}</span>
                  <span className="ml-1 rounded bg-zinc-800 px-1 py-0.5 font-mono text-[9px] text-zinc-400">
                    {item.hotkey}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <div>
              <div className="flex justify-between text-[10px] text-zinc-400">
                <span>{t('stage.reactivity')}</span>
                <span className="font-mono">{Math.round(config.reactivity * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.4}
                max={1.8}
                step={0.05}
                value={config.reactivity}
                onChange={(e) => onUpdateConfig({ reactivity: Number(e.target.value) })}
                className="mt-1 w-full accent-fuchsia-400"
              />
            </div>
            <div>
              <div className="flex justify-between text-[10px] text-zinc-400">
                <span>{t('stage.depth')}</span>
                <span className="font-mono">{Math.round(config.depth * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={1.6}
                step={0.05}
                value={config.depth}
                onChange={(e) => onUpdateConfig({ depth: Number(e.target.value) })}
                className="mt-1 w-full accent-cyan-400"
              />
            </div>
          </div>

          <label className="flex cursor-pointer items-center justify-between rounded-lg border border-zinc-800/80 bg-zinc-900/50 px-2.5 py-1.5 text-[11px] text-zinc-300">
            <span>{t('stage.autoCycle')}</span>
            <input
              type="checkbox"
              checked={config.autoCycle}
              onChange={(e) => onUpdateConfig({ autoCycle: e.target.checked })}
              className="accent-fuchsia-400"
            />
          </label>
        </section>

        {/* 3. Color Palettes */}
        <section className="space-y-2 border-t border-zinc-800/80 pt-3">
          <div className="flex items-center gap-1.5 text-[10px] font-black uppercase tracking-wider text-zinc-400">
            <Palette className="h-3.5 w-3.5 text-amber-400" />
            {t('stage.sectionPalette')}
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {STAGE_PALETTES.map((pal) => {
              const active = config.paletteId === pal.id;
              const colors =
                pal.id === 'custom'
                  ? [
                      config.customColors.primary,
                      config.customColors.secondary,
                      config.customColors.accent,
                    ]
                  : pal.swatches;
              return (
                <button
                  key={pal.id}
                  type="button"
                  onClick={() => onUpdateConfig({ paletteId: pal.id })}
                  className={`flex items-center justify-between rounded-xl border px-2.5 py-1.5 text-left text-[11px] font-semibold transition ${
                    active
                      ? 'border-amber-400 bg-amber-500/15 text-amber-100'
                      : 'border-zinc-800 bg-zinc-900/70 text-zinc-300 hover:border-zinc-700'
                  }`}
                >
                  <span className="truncate">{t(`stage.palette.${pal.id}` as never)}</span>
                  <span className="ml-1.5 flex shrink-0 items-center gap-0.5">
                    {colors.map((c, idx) => (
                      <span
                        key={idx}
                        className="h-3 w-3 rounded-full border border-white/20"
                        style={{ backgroundColor: c }}
                      />
                    ))}
                  </span>
                </button>
              );
            })}
          </div>

          {config.paletteId === 'custom' && (
            <div className="grid grid-cols-3 gap-2 rounded-xl border border-zinc-800 bg-zinc-900/60 p-2">
              {(['primary', 'secondary', 'accent'] as const).map((slot) => (
                <label key={slot} className="flex flex-col items-center gap-1 text-[10px] text-zinc-400">
                  <span className="capitalize">{slot}</span>
                  <input
                    type="color"
                    value={config.customColors[slot]}
                    onChange={(e) =>
                      onUpdateConfig({
                        customColors: {
                          ...config.customColors,
                          [slot]: e.target.value,
                        },
                      })
                    }
                    className="h-7 w-full cursor-pointer rounded border border-zinc-700 bg-transparent"
                  />
                </label>
              ))}
            </div>
          )}
        </section>

        {/* 4. Aspect Ratio & 3-Screen Auditorium Mapping */}
        <section className="space-y-2.5 border-t border-zinc-800/80 pt-3">
          <div className="flex items-center gap-1.5 text-[10px] font-black uppercase tracking-wider text-zinc-400">
            <Layers className="h-3.5 w-3.5 text-emerald-400" />
            {t('stage.sectionMapping')}
          </div>

          {/* Screen Output Aspect Ratio */}
          <div className="space-y-1.5">
            <div className="text-[10px] font-bold text-zinc-400">{t('stage.aspectRatioLabel')}</div>
            <div className="grid grid-cols-4 gap-1">
              {ASPECT_PRESETS.map((ap) => (
                <button
                  key={ap.id}
                  type="button"
                  onClick={() => onUpdateConfig({ aspectPreset: ap.id })}
                  className={`rounded-lg border px-1.5 py-1 text-[10px] font-bold transition ${
                    config.aspectPreset === ap.id
                      ? 'border-cyan-400 bg-cyan-500/20 text-cyan-100'
                      : 'border-zinc-800 bg-zinc-900/70 text-zinc-300 hover:border-zinc-700'
                  }`}
                >
                  {t(ap.labelKey as never)}
                </button>
              ))}
            </div>

            {config.aspectPreset === 'custom' && (
              <div className="grid grid-cols-2 gap-2 rounded-xl border border-zinc-800 bg-zinc-900/60 p-2">
                <label className="flex flex-col text-[10px] text-zinc-400">
                  <span>{t('stage.customAspectW')}</span>
                  <input
                    type="number"
                    min={1}
                    max={16000}
                    step={1}
                    value={config.customAspectW}
                    onChange={(e) =>
                      onUpdateConfig({ customAspectW: Math.max(1, Number(e.target.value) || 32) })
                    }
                    className="mt-0.5 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-100"
                  />
                </label>
                <label className="flex flex-col text-[10px] text-zinc-400">
                  <span>{t('stage.customAspectH')}</span>
                  <input
                    type="number"
                    min={1}
                    max={16000}
                    step={1}
                    value={config.customAspectH}
                    onChange={(e) =>
                      onUpdateConfig({ customAspectH: Math.max(1, Number(e.target.value) || 9) })
                    }
                    className="mt-0.5 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-100"
                  />
                </label>
              </div>
            )}

            {config.aspectPreset !== 'fill' && (
              <div className="flex items-center justify-between gap-2 pt-0.5">
                <span className="text-[10px] text-zinc-400">{t('stage.alignYLabel')}</span>
                <div className="grid grid-cols-3 gap-1">
                  {ALIGN_Y_OPTIONS.map((al) => (
                    <button
                      key={al.id}
                      type="button"
                      onClick={() => onUpdateConfig({ stageAlignY: al.id })}
                      className={`rounded-md border px-2 py-0.5 text-[10px] font-bold transition ${
                        config.stageAlignY === al.id
                          ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                          : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {t(al.labelKey as never)}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="text-[10px] font-bold text-zinc-400 pt-1">{t('stage.zoneSplitLabel')}</div>
          <div className="grid grid-cols-2 gap-1.5">
            {LAYOUT_PRESETS.map((lp) => (
              <button
                key={lp.id}
                type="button"
                onClick={() => handleLayoutPreset(lp.id)}
                className={`rounded-lg border px-2 py-1.5 text-[11px] font-bold transition ${
                  config.layoutPreset === lp.id
                    ? 'border-emerald-400 bg-emerald-500/20 text-emerald-100'
                    : 'border-zinc-800 bg-zinc-900/70 text-zinc-300 hover:border-zinc-700'
                }`}
              >
                {t(lp.labelKey as never)}
              </button>
            ))}
          </div>

          {config.layoutPreset !== 'panorama' && (
            <div>
              <div className="flex justify-between text-[10px] text-zinc-400">
                <span>{t('stage.screenGap')}</span>
                <span className="font-mono">{config.gapPct.toFixed(1)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={4}
                step={0.1}
                value={config.gapPct}
                onChange={(e) => onUpdateConfig({ gapPct: Number(e.target.value) })}
                className="mt-1 w-full accent-emerald-400"
              />
            </div>
          )}

          {config.layoutPreset === 'custom' && (
            <div className="space-y-2 rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5">
              {(['left', 'center', 'right'] as const).map((zKey) => {
                const z = config.zones[zKey];
                return (
                  <div key={zKey} className="space-y-1">
                    <div className="text-[10px] font-bold uppercase text-cyan-300">
                      {zKey === 'left'
                        ? 'Left Wing (L)'
                        : zKey === 'center'
                        ? 'Center Main (C)'
                        : 'Right Wing (R)'}
                    </div>
                    <div className="grid grid-cols-4 gap-1.5">
                      {(['x', 'y', 'w', 'h'] as const).map((field) => (
                        <label key={field} className="flex flex-col text-[9px] text-zinc-400">
                          <span className="uppercase">{field}%</span>
                          <input
                            type="number"
                            min={0}
                            max={100}
                            step={1}
                            value={Math.round(z[field])}
                            onChange={(e) =>
                              handleZoneChange(zKey, field, Number(e.target.value) || 0)
                            }
                            className="mt-0.5 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 font-mono text-[11px] text-zinc-100"
                          />
                        </label>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* 5. Logo & Event Branding */}
        <section className="space-y-2 border-t border-zinc-800/80 pt-3">
          <div className="flex items-center gap-1.5 text-[10px] font-black uppercase tracking-wider text-zinc-400">
            <ImageIcon className="h-3.5 w-3.5 text-cyan-400" />
            {t('stage.sectionLogo')}
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".png,.svg,.webp,.jpg,.jpeg,image/png,image/svg+xml,image/webp,image/jpeg"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onUploadLogo(f);
              e.target.value = '';
            }}
          />

          <div className="flex items-center gap-2">
            {logoUrl ? (
              <div className="flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-zinc-700 bg-black p-1">
                <img src={logoUrl} alt="Stage Logo" className="max-h-full max-w-full object-contain" />
              </div>
            ) : (
              <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-dashed border-zinc-700 bg-zinc-900 text-zinc-600">
                <ImageIcon className="h-5 w-5" />
              </div>
            )}

            <button
              type="button"
              disabled={logoUploading}
              onClick={() => fileInputRef.current?.click()}
              className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-[11px] font-bold text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              {logoUploading ? t('stage.logoUploading') : t('stage.uploadLogo')}
            </button>

            {logoUrl && (
              <button
                type="button"
                onClick={onDeleteLogo}
                title={t('stage.deleteLogo')}
                className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-2 text-rose-300 hover:bg-rose-500/20"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            )}
          </div>

          <div className="grid grid-cols-4 gap-1">
            {LOGO_PLACEMENTS.map((pl) => (
              <button
                key={pl.id}
                type="button"
                onClick={() => onUpdateConfig({ logoPlacement: pl.id })}
                className={`rounded-lg border px-1.5 py-1 text-[10px] font-bold transition ${
                  config.logoPlacement === pl.id
                    ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                    : 'border-zinc-800 bg-zinc-900/70 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {t(pl.labelKey as never)}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-3 gap-2">
            <div>
              <div className="text-[10px] text-zinc-400">
                {t('stage.logoSize')} {Math.round(config.logoScale * 100)}%
              </div>
              <input
                type="range"
                min={0.15}
                max={0.95}
                step={0.02}
                value={config.logoScale}
                onChange={(e) => onUpdateConfig({ logoScale: Number(e.target.value) })}
                className="w-full accent-cyan-400"
              />
            </div>
            <div>
              <div className="text-[10px] text-zinc-400">
                {t('stage.logoPulse')} {Math.round(config.logoPulse * 100)}%
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={config.logoPulse}
                onChange={(e) => onUpdateConfig({ logoPulse: Number(e.target.value) })}
                className="w-full accent-cyan-400"
              />
            </div>
            <div>
              <div className="text-[10px] text-zinc-400">
                {t('stage.logoGlow')} {Math.round(config.logoGlow * 100)}%
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={config.logoGlow}
                onChange={(e) => onUpdateConfig({ logoGlow: Number(e.target.value) })}
                className="w-full accent-cyan-400"
              />
            </div>
          </div>

          <input
            type="text"
            value={config.eventTitle}
            onChange={(e) => onUpdateConfig({ eventTitle: e.target.value })}
            placeholder={t('stage.eventTitlePlaceholder')}
            className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-[11px] text-zinc-100 placeholder:text-zinc-500 focus:border-cyan-500 focus:outline-none"
          />

          <label className="flex cursor-pointer items-center justify-between rounded-lg border border-zinc-800/80 bg-zinc-900/50 px-2.5 py-1.5 text-[11px] text-zinc-300">
            <span>{t('stage.showNowPlaying')}</span>
            <input
              type="checkbox"
              checked={config.showNowPlaying}
              onChange={(e) => onUpdateConfig({ showNowPlaying: e.target.checked })}
              className="accent-cyan-400"
            />
          </label>
        </section>
      </div>

      {/* Shortcuts Footer */}
      <div className="border-t border-zinc-800 bg-zinc-950/90 px-3 py-2 text-[10px] text-zinc-500">
        <strong className="text-zinc-300">1–5</strong> Style •{' '}
        <strong className="text-zinc-300">Q/W</strong> Color •{' '}
        <strong className="text-zinc-300">L</strong> Logo •{' '}
        <strong className="text-zinc-300">G</strong> Grid •{' '}
        <strong className="text-zinc-300">B</strong> Blackout •{' '}
        <strong className="text-zinc-300">S</strong> Strobe •{' '}
        <strong className="text-zinc-300">F</strong> Fullscreen
      </div>
    </aside>
  );
};
