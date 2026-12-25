"""Stage 3 Peak-Party & Harmonic Set Sequencer, R3 Outlier Filter, and MixPlan Validator."""

from __future__ import annotations

import itertools
import json
import statistics
from pathlib import Path
from typing import Any

from dijay.analysis.harmony import camelot_compatibility_score
from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.mixer.sampler import validate_sample_wav_path
from dijay.models import (
    ExcludedTrackReport,
    MasteringProfile,
    MixPlan,
    PlannerMode,
    SamplerEventSpec,
    SamplerSoundType,
    TrackBEntryMode,
    TrackDossier,
    TrackStatus,
    TransitionSpec,
    _validate_wav_path_syntax,
    atomic_write_json,
    atomic_write_text,
    load_project,
    save_project,
    utc_now,
)
from dijay.planner.cue_selector import (
    choose_target_bpm,
    compute_bpm_stretch_pct,
    estimate_total_bars,
    select_transition_spec,
)


def _total_bars_from_structure(
    dossier: TrackDossier,
    structure_doc: dict[str, Any] | None,
) -> int:
    if structure_doc:
        bars = structure_doc.get("bars") or structure_doc.get("bar_energy") or []
        if isinstance(bars, list) and bars:
            return len(bars)
        downbeats = structure_doc.get("downbeats") or []
        if isinstance(downbeats, list) and downbeats:
            return len(downbeats)
    return estimate_total_bars(dossier)


def compute_post_swap_bars(transition_bars: int) -> int:
    """Return number of whole 1-based bars consumed after swap_sample (ceiling for tb=1)."""
    tb = int(transition_bars)
    if tb <= 1:
        return 1
    return tb - (tb // 2)


def compute_next_min_cue_out_bar(prev_tr: TransitionSpec) -> int:
    """Minimum allowed `cue_out_bar` on the middle track following `prev_tr`."""
    mode = getattr(prev_tr, "track_b_entry_mode", TrackBEntryMode.AT_TRANSITION_START)
    if mode == TrackBEntryMode.CUE_IN_AT_SWAP:
        return int(prev_tr.cue_in_bar) + compute_post_swap_bars(prev_tr.transition_bars)
    if mode == TrackBEntryMode.START_ZERO_AT_SWAP:
        return 1 + compute_post_swap_bars(prev_tr.transition_bars)
    return int(prev_tr.cue_in_bar) + int(prev_tr.transition_bars)


def _pair_bridgeable(bpm_a: float, bpm_b: float, max_stretch_pct: float) -> bool:
    _, _, _, ok = choose_target_bpm(bpm_a, bpm_b, max_stretch_pct=max_stretch_pct)
    return ok


def _score_transition_pair(
    dossier_a: TrackDossier,
    dossier_b: TrackDossier,
    mode: PlannerMode,
    max_stretch_pct: float,
) -> float:
    """Score ordering edge `(a -> b)` for the given planner mode (higher is better)."""
    bpm_a = float(dossier_a.bpm)
    bpm_b = float(dossier_b.bpm)
    _, sa, sb, ok = choose_target_bpm(bpm_a, bpm_b, max_stretch_pct=max_stretch_pct)
    if not ok:
        return -1e9

    c_score, _ = camelot_compatibility_score(dossier_a.camelot, dossier_b.camelot)
    max_stretch = max(abs(sa), abs(sb))
    bpm_diff = bpm_b - bpm_a
    energy_diff = float(dossier_b.energy_avg_db) - float(dossier_a.energy_avg_db)

    if mode == PlannerMode.PEAK_PARTY:
        # Favor gentle rising BPM & energy arc + harmonic flow + minimal stretch
        rising_bpm_bonus = 2.0 if 0.0 <= bpm_diff <= 6.0 else (-2.5 * max(0.0, -bpm_diff))
        rising_energy_bonus = 0.8 if energy_diff >= -1.0 else -1.5
        return (
            6.0 * c_score
            - 1.0 * max_stretch
            + rising_bpm_bonus
            + rising_energy_bonus
        )

    # HARMONIC_SMOOTH
    return (
        12.0 * c_score
        - 1.5 * max_stretch
        + 0.4 * (1.0 if energy_diff >= -2.0 else -1.0)
    )


def _sequence_tracks(
    kept_ids: list[str],
    dossiers: dict[str, TrackDossier],
    mode: PlannerMode,
    max_stretch_pct: float,
) -> list[str]:
    """Find the optimal valid ordering of `kept_ids` satisfying <= max_stretch_pct on every pair."""
    n = len(kept_ids)
    if n <= 1:
        return list(kept_ids)

    # Exact search for up to 7 tracks (<= 5040 permutations)
    if n <= 7:
        best_order: list[str] | None = None
        best_score = -1e18
        for perm in itertools.permutations(kept_ids):
            valid = True
            score = 0.0
            for i in range(n - 1):
                da = dossiers[perm[i]]
                db = dossiers[perm[i + 1]]
                edge = _score_transition_pair(da, db, mode, max_stretch_pct)
                if edge <= -1e8:
                    valid = False
                    break
                score += edge
            if not valid:
                continue
            if mode == PlannerMode.PEAK_PARTY:
                first_bpm = float(dossiers[perm[0]].bpm)
                last_bpm = float(dossiers[perm[-1]].bpm)
                if last_bpm >= first_bpm:
                    score += 12.0 + 0.3 * (last_bpm - first_bpm)
                else:
                    score -= 10.0
                first_e = float(dossiers[perm[0]].energy_avg_db)
                last_e = float(dossiers[perm[-1]].energy_avg_db)
                if last_e >= first_e:
                    score += 3.0
            if score > best_score:
                best_score = score
                best_order = list(perm)
        if best_order is not None:
            return best_order
        raise ValueError(
            f"Cannot order tracks within ±{max_stretch_pct:.1f}% BPM stretch limit"
        )

    # Beam search + monotonic/Warnsdorff Hamiltonian seeds + 2-opt refinement for n >= 8
    sorted_by_bpm = sorted(kept_ids, key=lambda tid: (dossiers[tid].bpm, dossiers[tid].energy_avg_db, tid))
    idx_of = {tid: i for i, tid in enumerate(sorted_by_bpm)}
    bpm_rank = {tid: idx / max(1, n - 1) for idx, tid in enumerate(sorted_by_bpm)}
    beam_width = 64

    # Precompute symmetric bridgeability adjacency bitmasks and pairwise edge scores
    adj_mask = [0] * n
    edge_cache: dict[tuple[int, int], float] = {}
    for i in range(n):
        da = dossiers[sorted_by_bpm[i]]
        for j in range(n):
            if i == j:
                continue
            db = dossiers[sorted_by_bpm[j]]
            e = _score_transition_pair(da, db, mode, max_stretch_pct)
            if e > -1e8:
                adj_mask[i] |= 1 << j
                edge_cache[(i, j)] = e
    full_mask = (1 << n) - 1

    def _all_remaining_reachable(cand_idx: int, new_used_mask: int) -> bool:
        rem_mask = full_mask ^ new_used_mask
        if rem_mask == 0:
            return True
        start_bit = 1 << cand_idx
        allowed = rem_mask | start_bit
        visited = start_bit
        frontier = start_bit
        while frontier:
            nxt = 0
            f = frontier
            while f:
                lsb = f & -f
                u = lsb.bit_length() - 1
                nxt |= adj_mask[u]
                f ^= lsb
            nxt &= allowed & ~visited
            if not nxt:
                break
            visited |= nxt
            frontier = nxt
        return (visited & rem_mask) == rem_mask

    # Disconnected graphs can never have a Hamiltonian path
    if not _all_remaining_reachable(0, 1):
        raise ValueError(
            f"Cannot bridge all {n} tracks within ±{max_stretch_pct:.1f}% BPM stretch limit"
        )

    def _is_valid_order(order: list[str]) -> bool:
        return all((idx_of[order[i]], idx_of[order[i + 1]]) in edge_cache for i in range(len(order) - 1))

    def _path_total_score(order: list[str]) -> float:
        tot = 0.0
        for i in range(len(order) - 1):
            e = edge_cache.get((idx_of[order[i]], idx_of[order[i + 1]]))
            if e is None:
                return -1e18
            tot += e
        if mode == PlannerMode.PEAK_PARTY:
            first_bpm = float(dossiers[order[0]].bpm)
            last_bpm = float(dossiers[order[-1]].bpm)
            if last_bpm >= first_bpm:
                tot += 12.0 + 0.3 * (last_bpm - first_bpm)
            else:
                tot -= 10.0 + 0.3 * (first_bpm - last_bpm)
            first_e = float(dossiers[order[0]].energy_avg_db)
            last_e = float(dossiers[order[-1]].energy_avg_db)
            if last_e >= first_e:
                tot += 3.0
        return tot

    degrees = [adj_mask[i].bit_count() for i in range(n)]
    min_deg = min(degrees)
    min_bpm_val = float(dossiers[sorted_by_bpm[0]].bpm)
    max_bpm_val = float(dossiers[sorted_by_bpm[-1]].bpm)
    min_bpm_starts = {tid for tid in sorted_by_bpm if abs(float(dossiers[tid].bpm) - min_bpm_val) <= 1e-6}
    max_bpm_starts = {tid for tid in sorted_by_bpm if abs(float(dossiers[tid].bpm) - max_bpm_val) <= 1e-6}
    low_deg_starts = {sorted_by_bpm[i] for i in range(n) if degrees[i] <= min_deg + 1}

    BeamItem = tuple[float, float, list[str], int]

    def _select_diverse_beams(sorted_beams: list[BeamItem], width: int) -> list[BeamItem]:
        if len(sorted_beams) <= width:
            return sorted_beams

        groups: dict[str, list[BeamItem]] = {}
        for item in sorted_beams:
            groups.setdefault(item[2][0], []).append(item)

        cursors = {sid: 0 for sid in groups}
        chosen: list[BeamItem] = []
        chosen_paths: set[tuple[str, ...]] = set()

        def _take_round_robin(allowed_starts: list[str], quota: int) -> None:
            taken = 0
            while taken < quota and len(chosen) < width:
                progressed = False
                for sid in allowed_starts:
                    grp = groups.get(sid)
                    if not grp:
                        continue
                    pos = cursors[sid]
                    while pos < len(grp) and tuple(grp[pos][2]) in chosen_paths:
                        pos += 1
                    cursors[sid] = pos
                    if pos < len(grp):
                        item = grp[pos]
                        cursors[sid] = pos + 1
                        chosen.append(item)
                        chosen_paths.add(tuple(item[2]))
                        taken += 1
                        progressed = True
                        if taken >= quota or len(chosen) >= width:
                            break
                if not progressed:
                    break

        min_order = [tid for tid in sorted_by_bpm if tid in min_bpm_starts and tid in groups]
        max_order = [tid for tid in reversed(sorted_by_bpm) if tid in max_bpm_starts and tid in groups]
        low_deg_order = [
            sid for sid in groups if sid in low_deg_starts
        ]

        if mode == PlannerMode.PEAK_PARTY:
            _take_round_robin(min_order, max(8, width // 4))
            _take_round_robin(max_order, max(4, width // 8))
            _take_round_robin(low_deg_order, max(4, width // 8))
        else:
            _take_round_robin(min_order, max(4, width // 6))
            _take_round_robin(max_order, max(4, width // 6))
            _take_round_robin(low_deg_order, max(4, width // 6))

        # Give every surviving start node fair representation before filling by global rank
        all_group_order = list(groups.keys())
        _take_round_robin(all_group_order, min(width - len(chosen), 2 * len(all_group_order)))

        for item in sorted_beams:
            if len(chosen) >= width:
                break
            key = tuple(item[2])
            if key not in chosen_paths:
                chosen.append(item)
                chosen_paths.add(key)

        return chosen

    def _find_hamiltonian_dfs(
        start_indices: list[int],
        *,
        max_solutions: int = 12,
        per_start_solutions: int = 2,
        max_visits: int = 50_000,
    ) -> list[list[str]]:
        solutions: list[list[str]] = []
        visits = 0

        for s_idx in start_indices:
            if len(solutions) >= max_solutions or visits >= max_visits:
                break
            s_mask = 1 << s_idx
            if not _all_remaining_reachable(s_idx, s_mask):
                continue
            local_found = 0

            def _dfs(curr_idx: int, used_mask: int, path_idx: list[int]) -> bool:
                nonlocal visits, local_found
                visits += 1
                if visits > max_visits:
                    return True
                rem_mask = full_mask ^ used_mask
                if rem_mask == 0:
                    solutions.append([sorted_by_bpm[idx] for idx in path_idx])
                    local_found += 1
                    return local_found >= per_start_solutions or len(solutions) >= max_solutions

                nbr_mask = adj_mask[curr_idx] & rem_mask
                if not nbr_mask:
                    return False

                candidates_nb: list[tuple[int, float, int]] = []
                m = nbr_mask
                while m:
                    lsb = m & -m
                    nb = lsb.bit_length() - 1
                    m ^= lsb
                    new_mask = used_mask | lsb
                    if new_mask != full_mask and not _all_remaining_reachable(nb, new_mask):
                        continue
                    unvisited_deg = (adj_mask[nb] & (full_mask ^ new_mask)).bit_count()
                    candidates_nb.append((unvisited_deg, -edge_cache[(curr_idx, nb)], nb))

                if not candidates_nb:
                    return False

                candidates_nb.sort()
                for _deg, _neg_e, nb in candidates_nb:
                    path_idx.append(nb)
                    stop = _dfs(nb, used_mask | (1 << nb), path_idx)
                    path_idx.pop()
                    if stop or len(solutions) >= max_solutions or visits >= max_visits:
                        return True
                return False

            _dfs(s_idx, s_mask, [s_idx])

        return solutions

    # (priority_score, raw_edge_score, path, used_mask)
    beams: list[BeamItem] = []
    for i, tid in enumerate(sorted_by_bpm):
        m = 1 << i
        if _all_remaining_reachable(i, m):
            prio = 1.5 * (1.0 - bpm_rank[tid]) if mode == PlannerMode.PEAK_PARTY else 0.0
            beams.append((prio, 0.0, [tid], m))

    beam_completed = bool(beams)
    if beam_completed:
        for step in range(1, n):
            progress = float(step) / float(max(1, n - 1))
            next_beams: list[BeamItem] = []
            for _prio, sc, path, used_mask in beams:
                last_idx = idx_of[path[-1]]
                start_bonus = 1.5 * (1.0 - bpm_rank[path[0]]) if mode == PlannerMode.PEAK_PARTY else 0.0
                for c_idx, cand in enumerate(sorted_by_bpm):
                    c_bit = 1 << c_idx
                    if used_mask & c_bit:
                        continue
                    edge = edge_cache.get((last_idx, c_idx))
                    if edge is None:
                        continue
                    new_mask = used_mask | c_bit
                    if not _all_remaining_reachable(c_idx, new_mask):
                        continue
                    new_sc = sc + edge
                    arc_bonus = (
                        2.5 * (1.0 - abs(bpm_rank[cand] - progress))
                        if mode == PlannerMode.PEAK_PARTY
                        else 0.0
                    )
                    next_beams.append((new_sc + arc_bonus + start_bonus, new_sc, [*path, cand], new_mask))
            if not next_beams:
                beam_completed = False
                beams = []
                break
            next_beams.sort(key=lambda item: item[0], reverse=True)
            beams = _select_diverse_beams(next_beams, beam_width)

    candidates: list[list[str]] = []
    if beam_completed and beams:
        for b in beams:
            candidates.append(b[2])
            candidates.append(list(reversed(b[2])))

    # On any connected 1D BPM bridgeable interval graph, monotonic BPM order is a valid Hamiltonian path
    if _is_valid_order(sorted_by_bpm):
        candidates.append(list(sorted_by_bpm))
        candidates.append(list(reversed(sorted_by_bpm)))

    # Bounded Warnsdorff DFS Hamiltonian fallback/enrichment when beam search stalls or finds no path
    if not beam_completed or not candidates:
        dfs_starts: list[int] = []
        seen_starts: set[int] = set()
        priority_indices = (
            [i for i, tid in enumerate(sorted_by_bpm) if tid in min_bpm_starts]
            + [i for i in range(n - 1, -1, -1) if sorted_by_bpm[i] in max_bpm_starts]
            + sorted(
                [i for i, tid in enumerate(sorted_by_bpm) if tid in low_deg_starts],
                key=lambda i: (degrees[i], i),
            )
            + sorted(range(n), key=lambda i: (degrees[i], i))
        )
        for idx in priority_indices:
            if idx not in seen_starts:
                seen_starts.add(idx)
                dfs_starts.append(idx)
        for sol in _find_hamiltonian_dfs(dfs_starts):
            candidates.append(sol)
            candidates.append(list(reversed(sol)))

    if not candidates:
        raise ValueError(
            f"Cannot bridge all {n} tracks within ±{max_stretch_pct:.1f}% BPM stretch limit"
        )

    best_path = max(candidates, key=_path_total_score)
    best_total = _path_total_score(best_path)

    # Full reversal + local 2-opt segment reversal & pairwise swap refinement
    rev_path = list(reversed(best_path))
    rev_score = _path_total_score(rev_path)
    if rev_score > best_total + 1e-6:
        best_path = rev_path
        best_total = rev_score

    improved = True
    passes = 0
    while improved and passes < 200:
        improved = False
        passes += 1
        for i in range(n):
            for j in range(i + 1, n):
                # 2-opt segment reversal (preserves internal edges and reverses boundaries)
                seg_rev = best_path[:i] + list(reversed(best_path[i : j + 1])) + best_path[j + 1 :]
                seg_score = _path_total_score(seg_rev)
                if seg_score > best_total + 1e-6:
                    best_path = seg_rev
                    best_total = seg_score
                    improved = True
                    break

                # Single-pair swap
                cand_path = list(best_path)
                cand_path[i], cand_path[j] = cand_path[j], cand_path[i]
                cand_score = _path_total_score(cand_path)
                if cand_score > best_total + 1e-6:
                    best_path = cand_path
                    best_total = cand_score
                    improved = True
                    break
            if improved:
                break

    if best_total <= -1e8:
        raise ValueError(
            f"Cannot bridge all {n} tracks within ±{max_stretch_pct:.1f}% BPM stretch limit"
        )
    return best_path


def _filter_r3_outliers(
    track_ids: list[str],
    dossiers: dict[str, TrackDossier],
    source_urls: dict[str, str],
    cfg: DijaySettings,
) -> tuple[list[str], list[ExcludedTrackReport], float | None, list[str]]:
    """
    Filter out non-club tracks and > ±max_bpm_stretch_pct outliers around the densest
    club-tempo cluster (R3 filter for nonstop Vietmix/Vinahouse sets).
    """
    bpm_min = float(cfg.bpm_min)
    bpm_max = float(cfg.bpm_max)
    max_pct = float(cfg.max_bpm_stretch_pct)

    club_candidates: list[str] = []
    excluded: list[ExcludedTrackReport] = []
    warnings: list[str] = []

    for tid in track_ids:
        d = dossiers[tid]
        bpm = float(d.bpm)
        if bpm_min <= bpm <= bpm_max:
            club_candidates.append(tid)
        else:
            ref_mid = 0.5 * (bpm_min + bpm_max)
            delta_pct = round(((bpm - ref_mid) / ref_mid) * 100.0, 3)
            excluded.append(
                ExcludedTrackReport(
                    track_id=tid,
                    title=d.title,
                    source_url=source_urls.get(tid, ""),
                    bpm=round(bpm, 3),
                    bpm_delta_pct=delta_pct,
                    reason=(
                        f"BPM {bpm:.1f} outside club range [{bpm_min:.0f}, {bpm_max:.0f}] BPM"
                    ),
                )
            )

    if not club_candidates:
        warnings.append(
            f"No tracks fall inside club BPM range [{bpm_min:.0f}, {bpm_max:.0f}] BPM"
        )
        return [], excluded, None, warnings

    club_bpms = [float(dossiers[tid].bpm) for tid in club_candidates]
    club_median = statistics.median(club_bpms)
    anchor_cands = sorted(set(club_bpms) | {club_median})

    def _within_cluster(bpm: float, anchor: float) -> bool:
        if anchor <= 0.0 or bpm <= 0.0:
            return False
        d1 = abs((bpm - anchor) / anchor) * 100.0
        d2 = abs((anchor - bpm) / bpm) * 100.0
        return d1 <= max_pct + 1e-6 and d2 <= max_pct + 1e-6

    best_anchor = club_median
    best_cluster: list[str] = []
    best_key: tuple[int, float, float] = (-1, -1e9, -1e9)

    for anchor in anchor_cands:
        cluster = [tid for tid in club_candidates if _within_cluster(float(dossiers[tid].bpm), anchor)]
        spread = sum(abs(float(dossiers[tid].bpm) - anchor) for tid in cluster)
        key = (len(cluster), -abs(anchor - club_median), -spread)
        if key > best_key:
            best_key = key
            best_anchor = anchor
            best_cluster = cluster

    kept_set = set(best_cluster)
    for tid in club_candidates:
        if tid not in kept_set:
            d = dossiers[tid]
            bpm = float(d.bpm)
            delta_pct = round(((bpm - best_anchor) / best_anchor) * 100.0, 3)
            excluded.append(
                ExcludedTrackReport(
                    track_id=tid,
                    title=d.title,
                    source_url=source_urls.get(tid, ""),
                    bpm=round(bpm, 3),
                    bpm_delta_pct=delta_pct,
                    reason=(
                        f"BPM {bpm:.1f} diverges {delta_pct:+.2f}% (> ±{max_pct:.1f}%) "
                        f"from main club cluster ({best_anchor:.1f} BPM)"
                    ),
                )
            )

    if excluded:
        warnings.append(
            f"R3 filter excluded {len(excluded)} outlier track(s); kept {len(best_cluster)} "
            f"track(s) around {best_anchor:.1f} BPM"
        )

    return best_cluster, excluded, round(float(best_anchor), 3), warnings


def _write_r3_reports(
    paths: ProjectPaths,
    *,
    project_name: str,
    mode: PlannerMode,
    exclude_outliers: bool,
    cluster_center_bpm: float | None,
    kept_ids: list[str],
    dossiers: dict[str, TrackDossier],
    excluded: list[ExcludedTrackReport],
    warnings: list[str],
    cfg: DijaySettings,
) -> None:
    report_payload = {
        "project_name": project_name,
        "mode": mode.value,
        "exclude_outliers": exclude_outliers,
        "cluster_center_bpm": cluster_center_bpm,
        "max_bpm_stretch_pct": cfg.max_bpm_stretch_pct,
        "target_bpm_range": [cfg.bpm_min, cfg.bpm_max],
        "kept_tracks": [
            {
                "track_id": tid,
                "title": dossiers[tid].title,
                "bpm": dossiers[tid].bpm,
                "camelot": dossiers[tid].camelot,
                "energy_avg_db": dossiers[tid].energy_avg_db,
            }
            for tid in kept_ids
        ],
        "excluded_tracks": [ex.model_dump(mode="json") for ex in excluded],
        "warnings": warnings,
        "generated_at": utc_now().isoformat(),
    }
    atomic_write_json(paths.r3_filter_report_json, report_payload)

    lines = [
        f"# R3 Track Filter Report — {project_name}",
        "",
        f"- **Mode:** `{mode.value}`",
        f"- **Exclude outliers:** `{exclude_outliers}`",
        f"- **Target club BPM range:** `{cfg.bpm_min:.0f}–{cfg.bpm_max:.0f} BPM`",
        f"- **Max BPM stretch:** `±{cfg.max_bpm_stretch_pct:.1f}%`",
        f"- **Cluster anchor BPM:** `{cluster_center_bpm if cluster_center_bpm is not None else 'N/A'}`",
        f"- **Kept tracks:** `{len(kept_ids)}`",
        f"- **Excluded tracks:** `{len(excluded)}`",
        "",
        "## Kept Tracks",
        "",
        "| # | Track ID | Title | BPM | Camelot | Energy (dBFS) |",
        "|---|----------|-------|-----|---------|---------------|",
    ]
    for idx, tid in enumerate(kept_ids, start=1):
        d = dossiers[tid]
        lines.append(
            f"| {idx} | `{tid}` | {d.title} | {d.bpm:.2f} | {d.camelot} | {d.energy_avg_db:.2f} |"
        )
    if not kept_ids:
        lines.append("| - | *(none)* | - | - | - | - |")

    lines.extend(
        [
            "",
            "## Excluded Tracks",
            "",
            "| Track ID | Title | BPM | Delta (%) | Reason |",
            "|----------|-------|-----|-----------|--------|",
        ]
    )
    for ex in excluded:
        bpm_s = f"{ex.bpm:.2f}" if ex.bpm is not None else "-"
        delta_s = f"{ex.bpm_delta_pct:+.2f}%" if ex.bpm_delta_pct is not None else "-"
        lines.append(
            f"| `{ex.track_id}` | {ex.title} | {bpm_s} | {delta_s} | {ex.reason} |"
        )
    if not excluded:
        lines.append("| *(none)* | - | - | - | - |")

    if warnings:
        lines.extend(["", "## Warnings", ""])
        for w in warnings:
            lines.append(f"- {w}")

    atomic_write_text(paths.r3_filter_report_md, "\n".join(lines) + "\n")


def _validate_sampler_event_common(
    ev: SamplerEventSpec,
    location: str,
    *,
    project_root: Path | None = None,
) -> None:
    gain_db = float(ev.gain_db)
    if gain_db < -36.0 or gain_db > 6.0:
        raise ValueError(f"{location} gain_db={gain_db} out of valid range [-36.0, 6.0]")

    if ev.sound == SamplerSoundType.CUSTOM_WAV and not ev.wav_path:
        raise ValueError(f"{location} with sound='custom_wav' requires a non-empty wav_path")

    if ev.wav_path is not None:
        _validate_wav_path_syntax(ev.wav_path)
        if project_root is not None:
            validate_sample_wav_path(ev.wav_path, project_root=project_root)


def validate_mix_plan(
    plan: MixPlan,
    dossiers: dict[str, TrackDossier],
    settings: DijaySettings | None = None,
    structures: dict[str, dict[str, Any]] | None = None,
    project_root: Path | None = None,
) -> MixPlan:
    """
    Validate all DJ planning safety invariants on a `MixPlan`:
    - Every track in `track_order` exists in `dossiers`.
    - `transitions` matches sequential pairs in `track_order`.
    - Every BPM stretch (`bpm_stretch_a_pct`, `bpm_stretch_b_pct`, and recomputed from dossier BPMs) <= ±max_bpm_stretch_pct.
    - Cue bars satisfy `1 <= cue <= total_bars`.
    - Middle tracks do not overlap (`prev.cue_in_bar + prev.transition_bars <= next.cue_out_bar`).
    - At most 2 `fx_overlays` per transition.
    - Never more than 2 consecutive transitions with identical `(base_transition, fx_overlays)`.
    - Every `TransitionSpec.sampler_events` and `MixPlan.sampler_events` entry satisfies placement, gain, and `.wav` path invariants.
    """
    cfg = settings or get_settings()
    max_pct = float(cfg.max_bpm_stretch_pct)

    total_bars_by_track: dict[str, int] = {}
    for tid in plan.track_order:
        if tid not in dossiers:
            raise ValueError(f"Track '{tid}' in track_order not found in analyzed dossiers")
        total_bars_by_track[tid] = _total_bars_from_structure(
            dossiers[tid], (structures or {}).get(tid)
        )

    if len(plan.track_order) <= 1:
        if plan.transitions:
            raise ValueError(
                f"Expected 0 transitions for {len(plan.track_order)} track(s), got {len(plan.transitions)}"
            )
    else:
        expected_tr = len(plan.track_order) - 1
        if len(plan.transitions) != expected_tr:
            raise ValueError(
                f"Expected {expected_tr} transitions for {len(plan.track_order)} tracks, got {len(plan.transitions)}"
            )

        combos: list[tuple[str, tuple[str, ...]]] = []
        for idx, tr in enumerate(plan.transitions):
            exp_a = plan.track_order[idx]
            exp_b = plan.track_order[idx + 1]
            if tr.track_a_id != exp_a or tr.track_b_id != exp_b:
                raise ValueError(
                    f"Transition {idx} tracks ({tr.track_a_id} -> {tr.track_b_id}) "
                    f"do not match track_order ({exp_a} -> {exp_b})"
                )
            if tr.track_a_id not in dossiers or tr.track_b_id not in dossiers:
                raise ValueError(f"Transition {idx} references unknown track ID")

            da = dossiers[tr.track_a_id]
            db = dossiers[tr.track_b_id]

            actual_sa = compute_bpm_stretch_pct(float(da.bpm), float(tr.target_bpm))
            actual_sb = compute_bpm_stretch_pct(float(db.bpm), float(tr.target_bpm))
            for label, pct in (
                ("computed stretch A", actual_sa),
                ("computed stretch B", actual_sb),
                ("recorded stretch A", float(tr.bpm_stretch_a_pct)),
                ("recorded stretch B", float(tr.bpm_stretch_b_pct)),
            ):
                if abs(pct) > max_pct + 1e-6:
                    raise ValueError(
                        f"Transition {idx} ({tr.track_a_id}->{tr.track_b_id}) {label} "
                        f"{pct:+.2f}% exceeds ±{max_pct:.1f}% limit"
                    )

            bars_a = total_bars_by_track[tr.track_a_id]
            bars_b = total_bars_by_track[tr.track_b_id]
            if tr.cue_out_bar < 1 or tr.cue_out_bar > bars_a:
                raise ValueError(
                    f"Transition {idx} cue_out_bar={tr.cue_out_bar} out of bounds [1, {bars_a}] for '{tr.track_a_id}'"
                )
            if tr.cue_in_bar < 1 or tr.cue_in_bar > bars_b:
                raise ValueError(
                    f"Transition {idx} cue_in_bar={tr.cue_in_bar} out of bounds [1, {bars_b}] for '{tr.track_b_id}'"
                )
            if len(tr.fx_overlays) > 2:
                raise ValueError(f"Transition {idx} has {len(tr.fx_overlays)} fx_overlays (max 2)")

            for ev_idx, ev in enumerate(tr.sampler_events):
                loc = f"Transition {idx} sampler_events[{ev_idx}]"
                if ev.transition_index is not None and int(ev.transition_index) != int(tr.index):
                    raise ValueError(
                        f"{loc} has mismatched transition_index={ev.transition_index} (expected {tr.index})"
                    )
                _validate_sampler_event_common(ev, loc, project_root=project_root)

            if idx > 0:
                prev_tr = plan.transitions[idx - 1]
                if prev_tr.track_b_id == tr.track_a_id:
                    prev_mode = getattr(
                        prev_tr, "track_b_entry_mode", TrackBEntryMode.AT_TRANSITION_START
                    )
                    min_out = compute_next_min_cue_out_bar(prev_tr)
                    overlap_ok = True
                    if prev_mode == TrackBEntryMode.START_ZERO_AT_SWAP and structures:
                        st_mid = structures.get(tr.track_a_id) or {}
                        downbeats_mid = st_mid.get("downbeats") or []
                        mid_bpm = float(da.bpm)
                        if (
                            isinstance(downbeats_mid, list)
                            and int(tr.cue_out_bar) <= len(downbeats_mid)
                            and mid_bpm > 0.0
                        ):
                            tb_prev = int(prev_tr.transition_bars)
                            post_swap_beats = (
                                (tb_prev * 4) - ((tb_prev // 2) * 4)
                                if tb_prev >= 2
                                else 2
                            )
                            post_swap_in_sec = float(post_swap_beats) * 60.0 / mid_bpm
                            cue_out_sec_mid = float(downbeats_mid[int(tr.cue_out_bar) - 1])
                            if cue_out_sec_mid + 1e-3 < post_swap_in_sec:
                                overlap_ok = False
                        elif int(tr.cue_out_bar) < min_out:
                            overlap_ok = False
                    elif int(tr.cue_out_bar) < min_out:
                        overlap_ok = False

                    if not overlap_ok:
                        raise ValueError(
                            f"Transition {idx} cue_out_bar={tr.cue_out_bar} overlaps incoming "
                            f"transition {idx - 1} ending at bar {min_out} on '{tr.track_a_id}'"
                        )

            combos.append((tr.base_transition.value, tuple(fx.fx_type.value for fx in tr.fx_overlays)))

        for i in range(len(combos) - 2):
            if combos[i] == combos[i + 1] == combos[i + 2]:
                raise ValueError(
                    f"Transitions {i}..{i + 2} repeat identical combo {combos[i]} (> 2 consecutive repeats forbidden)"
                )

    for ev_idx, ev in enumerate(plan.sampler_events):
        loc = f"MixPlan.sampler_events[{ev_idx}]"
        has_tr = ev.transition_index is not None
        has_track = ev.track_id is not None and bool(ev.track_id.strip())
        if not has_tr and not has_track:
            raise ValueError(f"{loc} must specify either 'transition_index' or 'track_id'")
        if has_tr:
            tr_idx = int(ev.transition_index)  # type: ignore[arg-type]
            if tr_idx < 0 or tr_idx >= len(plan.transitions):
                raise ValueError(
                    f"{loc} transition_index={tr_idx} out of range [0, {max(0, len(plan.transitions) - 1)}]"
                )
        else:
            tid = ev.track_id.strip()  # type: ignore[union-attr]
            if tid not in total_bars_by_track:
                raise ValueError(f"{loc} track_id='{tid}' is not in plan.track_order")
            max_bars = total_bars_by_track[tid]
            if int(ev.bar) < 1 or int(ev.bar) > max_bars:
                raise ValueError(
                    f"{loc} bar={ev.bar} out of bounds [1, {max_bars}] for track '{tid}'"
                )
            if float(ev.beat) < 1.0 or float(ev.beat) >= 5.0:
                raise ValueError(f"{loc} beat={ev.beat} must be in [1.0, 5.0)")
        _validate_sampler_event_common(ev, loc, project_root=project_root)

    return plan


def build_mix_plan(
    project: str,
    mode: str = "peak_party",
    exclude_outliers: bool = True,
    output: Path | None = None,
    mastering_profile: str = "pa_club",
    projects_dir: Path | None = None,
    settings: DijaySettings | None = None,
    write_files: bool = True,
) -> MixPlan:
    """
    Sequence tracks, apply R3 outlier filtering, select downbeat/vocal-safe transitions,
    write `r3_filter_report.{json,md}` + `mix_plan.json`, and return the validated `MixPlan`.
    """
    try:
        planner_mode = PlannerMode(mode)
    except ValueError as exc:
        valid_modes = ", ".join(m.value for m in PlannerMode)
        raise ValueError(f"Invalid planner mode '{mode}'. Valid modes: {valid_modes}") from exc

    try:
        prof_enum = MasteringProfile(mastering_profile)
    except ValueError as exc:
        valid_profs = ", ".join(p.value for p in MasteringProfile)
        raise ValueError(
            f"Invalid mastering profile '{mastering_profile}'. Valid profiles: {valid_profs}"
        ) from exc

    cfg = settings or get_settings()
    if projects_dir is not None:
        cfg.projects_dir = projects_dir
    paths = cfg.get_project_paths(project)
    if not paths.project_json.is_file():
        raise FileNotFoundError(f"Project not found: {paths.project_json}")

    state = load_project(paths.project_json)
    if not state.tracks:
        raise ValueError(f"Project '{project}' has no tracks to plan")

    dossiers: dict[str, TrackDossier] = {}
    structures: dict[str, dict[str, Any]] = {}
    source_urls: dict[str, str] = {}

    for tid, rec in state.tracks.items():
        sha = rec.analysis_sha256 or rec.meta.sha256
        dossier_path = paths.analysis_json_for(sha, "dossier")
        structure_path = paths.analysis_json_for(sha, "structure")
        if not dossier_path.is_file():
            raise FileNotFoundError(
                f"Track '{tid}' is missing analysis/dossier.json ({dossier_path}). Run `dijay analyze {project}` first."
            )
        if not structure_path.is_file():
            raise FileNotFoundError(
                f"Track '{tid}' is missing analysis/structure.json ({structure_path}). Run `dijay analyze {project}` first."
            )
        dossiers[tid] = TrackDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
        structures[tid] = json.loads(structure_path.read_text(encoding="utf-8"))
        source_urls[tid] = rec.meta.source_url_or_path

    all_ids = list(state.tracks.keys())
    if exclude_outliers:
        kept_ids, excluded_reports, cluster_center_bpm, warnings = _filter_r3_outliers(
            all_ids, dossiers, source_urls, cfg
        )
    else:
        kept_ids = list(all_ids)
        excluded_reports = []
        bpms = [float(dossiers[tid].bpm) for tid in kept_ids]
        cluster_center_bpm = round(statistics.median(bpms), 3) if bpms else None
        warnings = []

    ordered_ids = _sequence_tracks(
        kept_ids,
        dossiers=dossiers,
        mode=planner_mode,
        max_stretch_pct=float(cfg.max_bpm_stretch_pct),
    )

    transitions: list[TransitionSpec] = []
    prev_combos: list[tuple[str, tuple[str, ...]]] = []
    min_cue_out_bar = 1

    for idx in range(max(0, len(ordered_ids) - 1)):
        tid_a = ordered_ids[idx]
        tid_b = ordered_ids[idx + 1]
        da = dossiers[tid_a]
        db = dossiers[tid_b]
        bars_a = _total_bars_from_structure(da, structures.get(tid_a))
        bars_b = _total_bars_from_structure(db, structures.get(tid_b))

        spec = select_transition_spec(
            index=idx,
            dossier_a=da,
            dossier_b=db,
            prev_combos=prev_combos,
            min_cue_out_bar=min_cue_out_bar,
            total_bars_a=bars_a,
            total_bars_b=bars_b,
            has_next_track=(idx < len(ordered_ids) - 2),
            settings=cfg,
        )
        transitions.append(spec)
        prev_combos.append(
            (spec.base_transition.value, tuple(fx.fx_type.value for fx in spec.fx_overlays))
        )
        min_cue_out_bar = compute_next_min_cue_out_bar(spec)

    plan = MixPlan(
        project_name=state.project_name,
        mode=planner_mode,
        track_order=ordered_ids,
        transitions=transitions,
        excluded_tracks=excluded_reports,
        mastering_profile=prof_enum,
    )
    validate_mix_plan(
        plan,
        dossiers=dossiers,
        settings=cfg,
        structures=structures,
        project_root=paths.root,
    )

    if write_files:
        _write_r3_reports(
            paths,
            project_name=state.project_name,
            mode=planner_mode,
            exclude_outliers=exclude_outliers,
            cluster_center_bpm=cluster_center_bpm,
            kept_ids=ordered_ids,
            dossiers=dossiers,
            excluded=excluded_reports,
            warnings=warnings,
            cfg=cfg,
        )
        plan_out = output if output is not None else paths.mix_plan_json
        atomic_write_json(plan_out, plan)

        excluded_map = {ex.track_id: ex.reason for ex in excluded_reports}
        for tid, rec in state.tracks.items():
            if tid in excluded_map:
                rec.excluded = True
                rec.exclude_reason = excluded_map[tid]
                rec.status = TrackStatus.EXCLUDED
            else:
                rec.excluded = False
                rec.exclude_reason = None
                rec.status = TrackStatus.READY
        state.mix_plan_path = str(plan_out)
        save_project(paths.project_json, state)

    return plan


def suggest_track_order(
    project: str,
    mode: str = "peak_party",
    exclude_outliers: bool = True,
    projects_dir: Path | None = None,
    settings: DijaySettings | None = None,
) -> dict[str, Any]:
    """Compute a draft MixPlan without mutating `mix_plan.json` or `project.json`."""
    plan = build_mix_plan(
        project=project,
        mode=mode,
        exclude_outliers=exclude_outliers,
        projects_dir=projects_dir,
        settings=settings,
        write_files=False,
    )
    return plan.model_dump(mode="json")
