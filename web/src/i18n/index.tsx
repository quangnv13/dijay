import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import {
  interpolate,
  translations,
  type Lang,
  type TranslationKey,
} from './translations';

export const LANG_STORAGE_KEY = 'dijay_lang';

interface I18nContextValue {
  lang: Lang;
  setLang: (next: Lang) => void;
  toggleLang: () => void;
  t: (key: TranslationKey, vars?: Record<string, string | number>) => string;
}

const I18nContext = createContext<I18nContextValue | null>(null);

function readInitialLang(): Lang {
  if (typeof window === 'undefined') return 'en';
  try {
    const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
    if (saved === 'vi' || saved === 'en') return saved;
  } catch {
    // ignore storage errors
  }
  return 'en';
}

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<Lang>(readInitialLang);

  useEffect(() => {
    document.documentElement.lang = lang;
    try {
      window.localStorage.setItem(LANG_STORAGE_KEY, lang);
    } catch {
      // ignore storage errors
    }
  }, [lang]);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
  }, []);

  const toggleLang = useCallback(() => {
    setLangState((prev) => (prev === 'en' ? 'vi' : 'en'));
  }, []);

  const t = useCallback(
    (key: TranslationKey, vars?: Record<string, string | number>) => {
      const dict = translations[lang] || translations.en;
      const tpl = dict[key] ?? translations.en[key] ?? key;
      return interpolate(tpl, vars);
    },
    [lang],
  );

  const value = useMemo<I18nContextValue>(
    () => ({ lang, setLang, toggleLang, t }),
    [lang, setLang, toggleLang, t],
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
};

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error('useI18n must be used within an I18nProvider');
  }
  return ctx;
}

export const LanguageSwitcher: React.FC<{ className?: string }> = ({ className = '' }) => {
  const { lang, setLang } = useI18n();

  return (
    <div
      role="group"
      aria-label="Language switcher"
      data-testid="lang-switcher"
      className={`inline-flex items-center rounded-xl border border-zinc-800 bg-zinc-900/90 p-0.5 text-[11px] font-bold ${className}`}
    >
      <button
        type="button"
        onClick={() => setLang('en')}
        aria-pressed={lang === 'en'}
        className={`rounded-lg px-2 py-1 transition ${
          lang === 'en'
            ? 'bg-cyan-500/25 text-cyan-200 shadow-sm'
            : 'text-zinc-400 hover:text-zinc-200'
        }`}
      >
        EN
      </button>
      <button
        type="button"
        onClick={() => setLang('vi')}
        aria-pressed={lang === 'vi'}
        className={`rounded-lg px-2 py-1 transition ${
          lang === 'vi'
            ? 'bg-cyan-500/25 text-cyan-200 shadow-sm'
            : 'text-zinc-400 hover:text-zinc-200'
        }`}
      >
        VI
      </button>
    </div>
  );
};
