"""Evaluate a completed Stage 2 auto-attribution run against saved reference labels & baseline."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def canon(s):
    k = re.sub(r'[^a-z0-9]', '', str(s).lower())
    return {
        'ea': 'electronicarts',
        'mlh': 'majorleaguehacking',
        'sfss': 'simonfraserstudentsociety',
        'monsterenergydrink': 'monsterenergy',
        'wics': 'sfuwomenincomputingscience',
        'enactus': 'enactussfu',
    }.get(k, k)


def extract_truth(r, year):
    if year == 2026:
        ns = r.get('matches', []) + r.get('other_exhibitors', [])
    elif year == 2025:
        ns = r.get('discovery_companies', r.get('routes', r.get('supported_companies', []) + ([r['other_exhibitor']] if r.get('other_exhibitor') else []))) if r.get('discovery_relevant') else []
    else:
        ns = r.get('supported_companies', []) + r.get('other_exhibitors', [])
    a = {canon(n.get('name', '') if isinstance(n, dict) else n) for n in ns} - {'', 'dev', 'shadysalley', 'microsoft'}
    shared = r.get('shared_merchandise_only') or (year == 2026 and r.get('shared_event_branding')) or 'everysponsor' in a
    return a - {'everysponsor'}, bool(shared and not (a - {'everysponsor'}))


def evaluate(year, stage2_dir, output_json=None):
    s2 = Path(stage2_dir).resolve()
    manifest = read(s2 / 'attribution-manifest.json')
    summary = read(s2 / 'summary.json')
    cfg = read(s2 / 'config.json')
    ctx_sponsors = {canon(s) for s in cfg['compact_context']['sponsors']}

    all_rows = manifest['auto_attributed'] + manifest['needs_review'] + manifest['rejected'] + manifest['invalid']
    ids = [r['id'] for r in all_rows]
    N = len(ids)
    assert N == manifest['album_size'] and len(set(ids)) == N, 'Manifest does not partition album cleanly'

    broad_map = {}
    if year == 2024:
        lpath = MAIN / 'Results/event2024/labels-sol61-v1/merged-labels.json'
        tmap = {r['id']: r for r in read(lpath)['images']}
    elif year == 2025:
        lpath = MAIN / 'Results/event2025/organizer-reference-v5/merged-reference.json'
        tmap = {r['id']: r for r in read(lpath)['images']}
    else:
        ldir = MAIN / 'Results/cache/reviews/e18d975b3375eaf9c3e7ffdb31e746e960ac44866ebb595b5754514e1c1df2c4'
        bdir = MAIN / 'Results/cache/reviews/6afdde67536951ee1af31a42d48bb8774c6b03d717f33541c19cad37fc1fc88f'
        tmap = {i: read(ldir / f'{i}.json') for i in ids}
        if bdir.is_dir():
            broad_map = {i: read(bdir / f'{i}.json') for i in ids if (bdir / f'{i}.json').exists()}

    truth_L, truth_sh, known = {}, set(), set()
    for i in ids:
        ns, sh = extract_truth(tmap[i], year)
        truth_L[i] = ns
        if sh:
            truth_sh.add(i)
        if year == 2025:
            if tmap[i].get('discovery_relevant'):
                known.add(i)
        else:
            if ns:
                known.add(i)

    named_known = {i for i in ids if truth_L[i]}
    named_in_ctx = {i for i in named_known if truth_L[i] & ctx_sponsors}

    # Load current 35% single-folder baseline
    base_m = read(MAIN / f'Results/reviews/pipeline{year}-single-folder-v1/manifest.json')
    base_folder = {r['id']: r['folder'] for r in base_m['rows']}

    base_active = len(base_folder)
    base_known = sum(1 for i in base_folder if i in known)
    base_top1 = sum(1 for i in base_folder if i in named_known and canon(base_folder[i]) in truth_L[i])
    base_top1_in_ctx = sum(1 for i in base_folder if i in named_in_ctx and canon(base_folder[i]) in truth_L[i])
    base_non_known = sum(1 for i in base_folder if i not in known)

    # Stage 2 evaluation
    auto = manifest['auto_attributed']
    rev = manifest['needs_review']
    active = auto + rev
    s2_rej = [r for r in manifest['rejected'] if r['route'] != 'stage1_filtered']
    s1_rej = [r for r in manifest['rejected'] if r['route'] == 'stage1_filtered']

    active_ids = {r['id'] for r in active}
    shortlist_ids = active_ids | {r['id'] for r in s2_rej} | {r['id'] for r in manifest['invalid']}

    known_in_shortlist = len(shortlist_ids & known)
    known_active = len(active_ids & known)
    known_s2_dropped = sorted((shortlist_ids & known) - active_ids)
    non_known_in_shortlist = len(shortlist_ids - known)
    non_known_s2_rejected = sum(1 for r in s2_rej if r['id'] not in known)

    # Designated sponsor accuracy across full album
    top1_all = sum(1 for r in active if r['id'] in named_known and r['primary_sponsors'] and canon(r['primary_sponsors'][0]) in truth_L[r['id']])
    prim_all = sum(1 for r in active if r['id'] in named_known and (set(canon(x) for x in r['primary_sponsors']) & truth_L[r['id']]))
    any_all = sum(1 for r in active if r['id'] in named_known and ((set(canon(x) for x in r['primary_sponsors']) | set(canon(x) for x in r['secondary_sponsors'])) & truth_L[r['id']]))
    top1_in_ctx = sum(1 for r in active if r['id'] in named_in_ctx and r['primary_sponsors'] and canon(r['primary_sponsors'][0]) in truth_L[r['id']])
    prim_in_ctx = sum(1 for r in active if r['id'] in named_in_ctx and (set(canon(x) for x in r['primary_sponsors']) & truth_L[r['id']]))

    auto_named = [r for r in auto if r['route'] == 'sponsor']
    auto_named_top1 = sum(1 for r in auto_named if r['primary_sponsors'] and canon(r['primary_sponsors'][0]) in truth_L[r['id']])
    auto_named_prim = sum(1 for r in auto_named if set(canon(x) for x in r['primary_sponsors']) & truth_L[r['id']])
    auto_shared_viol = sum(1 for r in auto_named if r['id'] in truth_sh)

    # Diagnostic split for Sol 6.1 reliability: unpromoted vs exemplar-promoted, plus 2026 broad/secondary & uninspected negatives
    def _sol_sec_or_broad_names(pid):
        rec = tmap[pid]
        sec = {canon(x['name'] if isinstance(x, dict) else x) for x in rec.get('secondary', [])}
        br = broad_map.get(pid, {})
        bn = {canon(x['name'] if isinstance(x, dict) else x) for x in br.get('matches', []) + br.get('other_exhibitors', [])}
        return (truth_L[pid] | sec | bn) - {'', 'dev', 'shadysalley', 'microsoft'}

    auto_named_broad_or_sec = sum(
        1 for r in auto_named
        if set(canon(x) for x in r['primary_sponsors']) & _sol_sec_or_broad_names(r['id'])
    )
    auto_named_uninspected_sol_neg = sum(
        1 for r in auto_named
        if not (set(canon(x) for x in r['primary_sponsors']) & _sol_sec_or_broad_names(r['id']))
        and 'Prior reviewed negative' in str(tmap[r['id']].get('focus_summary', ''))
    )
    auto_unprom = [r for r in auto_named if not r.get('exemplar_promoted')]
    auto_prom = [r for r in auto_named if r.get('exemplar_promoted')]
    auto_unprom_prim = sum(1 for r in auto_unprom if set(canon(x) for x in r['primary_sponsors']) & truth_L[r['id']])
    auto_unprom_broad = sum(1 for r in auto_unprom if set(canon(x) for x in r['primary_sponsors']) & _sol_sec_or_broad_names(r['id']))
    auto_prom_prim = sum(1 for r in auto_prom if set(canon(x) for x in r['primary_sponsors']) & truth_L[r['id']])
    auto_prom_broad = sum(1 for r in auto_prom if set(canon(x) for x in r['primary_sponsors']) & _sol_sec_or_broad_names(r['id']))
    sol_prior_neg_total = sum(1 for i in ids if 'Prior reviewed negative' in str(tmap[i].get('focus_summary', '')))

    # Folder-level precision breakdown
    folder_stats = []
    for folder_name, cnt in Counter(r['folder'] for r in active).most_common():
        f_rows = [r for r in active if r['folder'] == folder_name]
        hits = sum(
            1 for r in f_rows
            if (canon(folder_name) in truth_L[r['id']]) or (folder_name == 'Every sponsor' and r['id'] in truth_sh)
        )
        folder_stats.append({'folder': folder_name, 'total': cnt, 'known_hits': hits, 'hit_rate': round(hits / cnt, 3)})

    # Every sponsor (shared_only) explicit recall & precision across ALL shared_only photos
    shared_in_shortlist = len(shortlist_ids & truth_sh)
    shared_routed_every = sum(1 for r in active if r['id'] in truth_sh and r['folder'] == 'Every sponsor')
    shared_active_any = len(active_ids & truth_sh)
    every_folder_rows = [r for r in active if r['folder'] == 'Every sponsor']
    every_folder_hits = sum(1 for r in every_folder_rows if r['id'] in truth_sh)
    base_shared_recovered = sum(1 for i in base_folder if i in truth_sh)
    base_shared_routed_every = sum(1 for i, f in base_folder.items() if i in truth_sh and f == 'Every sponsor')

    # Human review workload scenarios (assuming 5s per photo in unverified baseline / needs_review, 1.5s quick skim in auto_attributed)
    base_human_min_5s = base_active * 5.0 / 60.0
    s2_human_min_flat5s = len(active) * 5.0 / 60.0
    s2_human_min_tiered = (len(auto) * 1.5 + len(rev) * 5.0) / 60.0

    result = {
        'year': year,
        'album_size': N,
        'known_total': len(known),
        'named_known_total': len(named_known),
        'named_in_ctx_total': len(named_in_ctx),
        'shared_only_total': len(truth_sh),
        'shared_only_in_known': len(truth_sh & known),
        'every_sponsor_metrics': {
            'total_shared_only': len(truth_sh),
            'baseline_35pct_in_queue': base_shared_recovered,
            'baseline_35pct_routed_every': base_shared_routed_every,
            'stage2_in_shortlist': shared_in_shortlist,
            'stage2_active_any': shared_active_any,
            'stage2_routed_every_sponsor': shared_routed_every,
            'stage2_every_recall_pct': round(100 * shared_routed_every / len(truth_sh), 1) if truth_sh else None,
            'stage2_every_folder_total': len(every_folder_rows),
            'stage2_every_folder_hits': every_folder_hits,
            'stage2_every_folder_hit_rate_pct': round(100 * every_folder_hits / len(every_folder_rows), 1) if every_folder_rows else None,
        },
        'baseline_35pct_single_folder': {
            'active_photos': base_active,
            'active_pct': round(100 * base_active / N, 1),
            'known_recovered': base_known,
            'known_coverage_pct': round(100 * base_known / len(known), 1),
            'named_top1_correct': base_top1,
            'named_top1_pct': round(100 * base_top1 / len(named_known), 1),
            'named_top1_in_ctx_pct': round(100 * base_top1_in_ctx / len(named_in_ctx), 1) if named_in_ctx else None,
            'non_known_in_folders': base_non_known,
            'folder_hit_rate_pct': round(100 * base_top1 / base_active, 1),
            'human_minutes_at_5s': round(base_human_min_5s, 2),
        },
        'stage2_auto_attribution': {
            'shortlist_count': len(shortlist_ids),
            'known_in_shortlist': known_in_shortlist,
            'active_photos': len(active),
            'active_pct': round(100 * len(active) / N, 1),
            'auto_attributed': len(auto),
            'needs_review': len(rev),
            'stage2_rejected': len(s2_rej),
            'invalid': len(manifest['invalid']),
            'known_recovered': known_active,
            'known_coverage_pct': round(100 * known_active / len(known), 1),
            'stage2_known_retention_pct': round(100 * known_active / known_in_shortlist, 1) if known_in_shortlist else None,
            'named_top1_correct': top1_all,
            'named_top1_pct': round(100 * top1_all / len(named_known), 1),
            'named_primary_correct': prim_all,
            'named_primary_pct': round(100 * prim_all / len(named_known), 1),
            'named_any_correct': any_all,
            'named_top1_in_ctx_correct': top1_in_ctx,
            'named_top1_in_ctx_pct': round(100 * top1_in_ctx / len(named_in_ctx), 1) if named_in_ctx else None,
            'named_primary_in_ctx_pct': round(100 * prim_in_ctx / len(named_in_ctx), 1) if named_in_ctx else None,
            'non_known_in_active_folders': len(active_ids - known),
            'non_known_s2_rejected': non_known_s2_rejected,
            'non_known_s2_rejection_pct_unverified': round(100 * non_known_s2_rejected / non_known_in_shortlist, 1) if non_known_in_shortlist else None,
            'active_folder_hit_rate_pct': round(100 * top1_all / len(active), 1) if active else None,
            'auto_named_total': len(auto_named),
            'auto_named_top1_match': auto_named_top1,
            'auto_named_primary_match': auto_named_prim,
            'auto_named_primary_match_pct': round(100 * auto_named_prim / len(auto_named), 1) if auto_named else None,
            'auto_named_broad_or_sec_match': auto_named_broad_or_sec,
            'auto_named_broad_or_sec_pct': round(100 * auto_named_broad_or_sec / len(auto_named), 1) if auto_named else None,
            'auto_named_uninspected_sol_neg': auto_named_uninspected_sol_neg,
            'auto_unpromoted_split': {
                'total': len(auto_unprom),
                'primary_match': auto_unprom_prim,
                'broad_or_sec_match': auto_unprom_broad,
            },
            'auto_promoted_split': {
                'total': len(auto_prom),
                'primary_match': auto_prom_prim,
                'broad_or_sec_match': auto_prom_broad,
            },
            'sol_prior_reviewed_negative_album_count': sol_prior_neg_total,
            'auto_shared_violations': auto_shared_viol,
            'safety_floor_overrides': summary['safety_floor_overrides'],
            'host_guard_triggers': summary['host_guard_triggers'],
            'off_list_rejections': summary['off_list_rejections'],
            'human_minutes_flat_5s': round(s2_human_min_flat5s, 2),
            'human_minutes_tiered_1p5s_auto_5s_rev': round(s2_human_min_tiered, 2),
            'active_photo_reduction_vs_baseline_pct': round(100 * (base_active - len(active)) / base_active, 1),
            'timing': {
                'total_seconds': round(summary['total_seconds'], 2),
                'mean_fresh_seconds': round(summary['mean_fresh_seconds_per_photo'], 2) if summary['mean_fresh_seconds_per_photo'] else None,
                'projected_stage2_hours_per_1000': round(summary['projected_stage2_hours_per_1000'], 2) if summary['projected_stage2_hours_per_1000'] else None,
                'projected_cold_total_hours_per_1000': round(summary['projected_cold_total_hours_per_1000'], 2) if summary['projected_cold_total_hours_per_1000'] else None,
            },
        },
        'known_dropped_by_stage2_ids': known_s2_dropped,
        'folder_stats': folder_stats,
        'limits': [
            'Saved Sol/organizer model labels are practical evidence, not human-verified truth.',
            'Unverified negatives rejected by Stage 2 represent review workload removal, not proven false-positive precision.',
        ],
    }

    if output_json:
        Path(output_json).write_text(json.dumps(result, indent=2) + '\n')

    b = result['baseline_35pct_single_folder']
    s = result['stage2_auto_attribution']
    print(f'================ EVENT {year} FULL-ALBUM EVALUATION (N={N}) ================')
    print(f"Baseline 35% single-folder: active={b['active_photos']} ({b['active_pct']}%) | known={b['known_recovered']}/{len(known)} ({b['known_coverage_pct']}%) | right_folder={b['named_top1_correct']}/{len(named_known)} ({b['named_top1_pct']}%) | non_known_clutter={b['non_known_in_folders']} | hit_rate={b['folder_hit_rate_pct']}%")
    print(f"Stage 2 Auto-Attribution:   active={s['active_photos']} ({s['active_pct']}%, auto={s['auto_attributed']}, rev={s['needs_review']}) | known={s['known_recovered']}/{len(known)} ({s['known_coverage_pct']}%, S2_ret={s['stage2_known_retention_pct']}%) | right_folder={s['named_top1_correct']}/{len(named_known)} ({s['named_top1_pct']}%, in_ctx={s['named_top1_in_ctx_correct']}/{len(named_in_ctx)}={s['named_top1_in_ctx_pct']}%) | non_known_clutter={s['non_known_in_active_folders']} | hit_rate={s['active_folder_hit_rate_pct']}%")
    print(f"  Auto-tier named match: {s['auto_named_primary_match']}/{s['auto_named_total']} ({s['auto_named_primary_match_pct']}% primary) | {s['auto_named_broad_or_sec_match']}/{s['auto_named_total']} ({s['auto_named_broad_or_sec_pct']}% incl. Sol secondary/broad) | uninspected_sol_neg={s['auto_named_uninspected_sol_neg']} | top1={s['auto_named_top1_match']} | shared_viol={s['auto_shared_violations']}")
    print(f"  Auto split: unpromoted={s['auto_unpromoted_split']['primary_match']}/{s['auto_unpromoted_split']['total']} (broad={s['auto_unpromoted_split']['broad_or_sec_match']}) | exemplar_promoted={s['auto_promoted_split']['primary_match']}/{s['auto_promoted_split']['total']} (broad={s['auto_promoted_split']['broad_or_sec_match']})")
    em = result['every_sponsor_metrics']
    print(f"  Every sponsor (shared_only): total={em['total_shared_only']} | in_shortlist={em['stage2_in_shortlist']} | routed_every={em['stage2_routed_every_sponsor']} ({em['stage2_every_recall_pct']}%) | folder={em['stage2_every_folder_hits']}/{em['stage2_every_folder_total']} ({em['stage2_every_folder_hit_rate_pct']}%)")
    print(f"  Workload: active photos {b['active_photos']} -> {s['active_photos']} ({s['active_photo_reduction_vs_baseline_pct']:+.1f}% reduction) | human min: {b['human_minutes_at_5s']}m -> {s['human_minutes_flat_5s']}m (flat 5s) / {s['human_minutes_tiered_1p5s_auto_5s_rev']}m (tiered)")
    print(f"  Guards: safety_floor={s['safety_floor_overrides']}, host_guard={s['host_guard_triggers']}, off_list={s['off_list_rejections']}")
    print(f"  Runtime: {s['timing']}")
    print(f"  Top folders: {folder_stats[:10]}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, required=True, choices=[2024, 2025, 2026])
    ap.add_argument('--stage2-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    evaluate(args.year, args.stage2_dir, args.output)


if __name__ == '__main__':
    main()
