import React from 'react';

interface Props {
  camelot: string | null | undefined;
  musicalKey?: string | null;
}

const CAMELOT_COLORS: Record<number, string> = {
  1: 'bg-rose-500/20 text-rose-300 ring-rose-500/40',
  2: 'bg-orange-500/20 text-orange-300 ring-orange-500/40',
  3: 'bg-amber-500/20 text-amber-300 ring-amber-500/40',
  4: 'bg-yellow-500/20 text-yellow-300 ring-yellow-500/40',
  5: 'bg-lime-500/20 text-lime-300 ring-lime-500/40',
  6: 'bg-emerald-500/20 text-emerald-300 ring-emerald-500/40',
  7: 'bg-teal-500/20 text-teal-300 ring-teal-500/40',
  8: 'bg-cyan-500/20 text-cyan-300 ring-cyan-500/40',
  9: 'bg-sky-500/20 text-sky-300 ring-sky-500/40',
  10: 'bg-indigo-500/20 text-indigo-300 ring-indigo-500/40',
  11: 'bg-violet-500/20 text-violet-300 ring-violet-500/40',
  12: 'bg-fuchsia-500/20 text-fuchsia-300 ring-fuchsia-500/40',
};

export const CamelotPill: React.FC<Props> = ({ camelot, musicalKey }) => {
  if (!camelot) {
    return (
      <span className="inline-flex items-center rounded-md bg-zinc-800 px-2 py-0.5 text-xs text-zinc-400">
        —
      </span>
    );
  }
  const num = parseInt(camelot, 10);
  const cls = CAMELOT_COLORS[num] || 'bg-zinc-800 text-zinc-200 ring-zinc-700';

  return (
    <span
      title={musicalKey || camelot}
      className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-bold ring-1 ${cls}`}
    >
      <span>{camelot}</span>
      {musicalKey && <span className="font-normal opacity-75">({musicalKey})</span>}
    </span>
  );
};
