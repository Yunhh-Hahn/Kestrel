"""Opt-in shortlist experiments. No labels, reference images in prompts or new Ready decisions."""
from collections import Counter, defaultdict, deque
import math
import time

import numpy as np


def add_options(parser):
    parser.add_argument('--sponsor-yield', action='store_true',
                        help='Per-sponsor stopping, capped exemplar rescue and bounded Review buffer')
    parser.add_argument('--extra-review-fraction', type=float, default=0.0,
                        help='Optional additional Review slots as a fraction of album size (e.g. 0.035)')
    parser.add_argument('--max-unresolved-fraction', type=float, default=0.05,
                        help='Cap unjudged Company unresolved buffer rows to this album fraction (default 0.05)')
    parser.add_argument('--no-review-bursts', action='store_true',
                        help='Disable Stage 3 same-camera burst suggestions for Review')
    parser.add_argument('--product-check', action='store_true',
                        help='Opt-in tiled OCR review warnings for conflicting package brands')
    parser.add_argument('--reference-recovery', action='store_true',
                        help='Experimental Review-only checks of matching visual leads and verified products')


def validate_options(sponsor_yield, prioritize_ready, fraction, max_unresolved_fraction=0.05):
    if not 0 <= fraction <= 1:
        raise ValueError('--extra-review-fraction must be in [0, 1]')
    if not 0 <= max_unresolved_fraction <= 1:
        raise ValueError('--max-unresolved-fraction must be in [0, 1]')
    if sponsor_yield and not prioritize_ready:
        raise ValueError('--sponsor-yield requires --prioritize-ready')


class SponsorYield:
    """Keep strong evidence and burst anchors. Defer weak visual tails after six observations."""

    def __init__(self, protected):
        self.protected = set(protected)
        self.history = defaultdict(lambda: deque(maxlen=6))
        self.omitted = set()

    def defer(self, packet):
        if (packet['id'] in self.protected or packet['safety_floor']['eligible']
                or packet['ocr_hits'] or packet['product_hits'] or packet['shared_hits']
                or not packet['visual_top5']):
            return False
        recent = self.history.get(packet['visual_top5'][0]['owner'])
        if recent and len(recent) == 6 and sum(recent) < 2:
            self.omitted.add(packet['id'])
            return True
        return False

    def observe(self, packet, parsed):
        if not parsed or not packet['visual_top5']:
            return
        lead = packet['visual_top5'][0]
        if lead['z_score'] >= 1.5:
            owner = lead['owner']
            self.history[owner].append(
                parsed.get('route') == 'sponsor' and parsed.get('confidence') == 'high'
                and any(name.casefold() == owner.casefold() for name in parsed.get('primary_sponsors') or [])
            )

    def select_exemplars(self, candidates, buffer):
        counts = Counter()
        selected = []
        for candidate in candidates:
            bank = candidate['bank']
            counts[bank] += 1
            if bank == 'Every sponsor' or counts[bank] > 8:
                buffer[candidate['id']] = 'shared' if bank == 'Every sponsor' else 'cap'
            else:
                selected.append(candidate)
        return selected


def _ready_matches(built, candidates, anchors):
    """Return the best matching Ready sponsor for each target, never an assignment."""
    if not candidates or not anchors:
        return {}
    from stage1_signal_fusion import _read_exif_meta
    from stage25_exemplar_rescue import load_crop_features

    ids = list(candidates) + list(anchors)
    features = {i: load_crop_features(built['embedding_by_id'][i]) for i in ids}
    if any(len(x) < 2 for x in features.values()):
        return {}
    # Remove the event's common background. The first vector represents the entire image.
    mean = np.concatenate([x[1:] for x in features.values()]).mean(axis=0)
    for x in features.values():
        x -= mean
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)
    meta = {i: _read_exif_meta(built['file_by_id'][i]) for i in ids}
    offsets = np.cumsum([0] + [len(features[i])-1 for i in anchors])
    tiles = np.concatenate([features[i][1:] for i in anchors]).T
    scenes = np.stack([features[i][0] for i in anchors])
    owners = list(anchors.values())
    matches = {}
    for i in candidates:
        # Score a single target at a time to bound the temporary similarity matrix.
        x = features[i]
        local = np.maximum.reduceat(x[1:] @ tiles, offsets[:-1], axis=1)
        scores = .6 * np.sort(local, axis=0)[-3:].mean(axis=0) + .2 * (scenes @ x[0])
        stamp, camera = meta[i]
        if camera and camera != '||' and stamp is not None:
            for j, anchor in enumerate(anchors):
                other, source = meta[anchor]
                if source == camera and other is not None:
                    scores[j] += .2 / (1 + abs(stamp - other) / 60)
        matches[i] = owners[int(scores.argmax())]
    return matches


def nominate(stage1_dir, built, candidates, ready, raw, budget):
    """Use the verified package owner first, then visual/Ready agreement in shortlist order."""
    if not budget or not candidates:
        return {}
    from deferred_recheck import product_matches

    ctx = built['compact_context']
    excluded = {name.casefold() for k in ('opt_out_sponsors', 'host_names', 'organizer_names')
                for name in ctx.get(k, []) if isinstance(name, str)}
    allowed = {s for s in ctx['sponsors'] if s.casefold() not in excluded}
    products = product_matches(stage1_dir, built['embedding_by_id'], list(candidates), ctx)
    anchors = {}
    for row in ready:
        i, owner = row['id'], row['folder']
        record = raw.get(i, {})
        parsed = record.get('parsed') or {}
        if (row['route'] == 'sponsor' and row['confidence'] == 'high' and owner in allowed
                and row['primary_sponsors'] == [owner] and 'raw' in record
                and parsed.get('route') == 'sponsor' and owner in parsed.get('primary_sponsors', [])
                and not any(row.get(k) for k in ('collision', 'burst_only', 'host_guard_triggered', 'override_used'))):
            anchors[i] = owner
    nearest = _ready_matches(built, candidates, anchors)
    selected = {}
    for i in sorted(candidates, key=lambda key: key not in products):
        visual = candidates[i]['visual_top5']
        if i in products:
            owner = products[i][0]
        elif visual and visual[0]['owner'] == nearest.get(i):
            owner = nearest[i]
        else:
            continue
        if owner in allowed:
            selected[i] = owner
            if len(selected) == budget:
                break
    return selected


def confirmed(record, packet, ctx, owner, guard):
    parsed = record.get('parsed') or {}
    if record.get('error') or parsed.get('route') != 'sponsor' or parsed.get('confidence') != 'high':
        return False
    decision = guard(parsed, packet, ctx)
    return (decision['tier'] != 'rejected' and decision['route'] == 'sponsor'
            and decision['folder'] == owner and decision['primary_sponsors'] == [owner]
            and not any(decision.get(k) for k in ('override_used', 'off_list_rejected',
                                                  'host_guard_triggered', 'burst_only', 'collision')))


def restore_recheck_reviews(stage1_dir, manifest, raw, buffer, context, nominations):
    """Restore buffered misses only with three local product crops or three sponsor photos."""
    from stage3_unified_router import _assign_review_burst_stacks
    from stage2_sponsor_attribution import folder_counts

    eligible = nominations.keys() & buffer.keys() if buffer else set(nominations.keys())
    if not eligible:
        return 0
    excluded = {name.casefold() for k in ('opt_out_sponsors', 'host_names', 'organizer_names')
                for name in context.get(k, []) if isinstance(name, str)}
    excluded.update(('every sponsor', 'company unresolved'))
    allowed = {s for s in context['sponsors'] if s.casefold() not in excluded}
    restored = set()
    review = manifest['needs_review']
    for row in manifest['rejected']:
        i = row['id']
        if i not in eligible or row['route'] != 'none':
            continue
        record = raw.get(i, {})
        parsed = record.get('parsed') or {}
        # A guard can turn a named answer into 'none'. Require an actual unnamed answer, too.
        if ('raw' not in record or record.get('error') or parsed.get('route') != 'none'
                or parsed.get('primary_sponsors') or parsed.get('secondary_sponsors')
                or any(row.get(k) for k in ('primary_sponsors', 'secondary_sponsors', 'host_guard_triggered',
                                            'off_list_rejected', 'override_used', 'burst_only', 'collision',
                                            'vgr_used', 'escalated'))):
            continue
        trace = dict(reason='recheck_fallback', previous_route='none',
                     previous_confidence=row.get('confidence'), previous_evidence=row.get('evidence'))
        item = dict(row, tier='needs_review', route='sponsor', confidence='low',
                    primary_sponsors=[], secondary_sponsors=[], meta_source='recheck_review',
                    review_reason=buffer.get(i, 'recheck'), review_evidence=trace)
        # The product z-score and face cosine are independent, incomparable signals.
        # Keep both destinations when they differ, with just one Review decision.
        hints = []
        for kind, (owner, score, support) in nominations[i].items():
            if owner not in allowed or support < 3:
                continue
            if kind == 'product':
                trace['product'] = dict(sponsor=owner, z_score=score, matching_crops=support)
                hints.append(f'{support} crops resemble the same verified {owner} product (z = {score:.2f}).')
            elif kind == 'repeat':
                trace['repeat'] = dict(sponsor=owner, similarity=score, supporting_photos=support)
                item['rep_face_sim'] = score
                hints.append(f'A face resembles one seen in {support} other {owner} photos (similarity {score:.3f}).')
            else:
                continue
            if owner not in item['primary_sponsors']:
                item['primary_sponsors'].append(owner)
        if not hints:
            continue
        item.update(folder=item['primary_sponsors'][0],
                    evidence=' '.join(hints + ['The model found no sponsor. Please check before keeping.']))
        review.append(item)
        restored.add(i)
    if restored:
        manifest['rejected'] = [r for r in manifest['rejected'] if r['id'] not in restored]
        manifest['folder_counts']['needs_review'] = folder_counts(review)
        manifest['needs_review_unique_stacks'] = _assign_review_burst_stacks(review, stage1_dir)
    return len(restored)


def extend_review(stage1_dir, built, manifest, raw, buffer, fraction, reference, judge, guard,
                  max_unresolved_fraction=0.05):
    """Freeze fusion first. Only unjudged, still-filtered shortlist rows can spend extra slots."""
    from stage3_unified_router import _assign_review_burst_stacks
    from stage2_sponsor_attribution import folder_counts

    started = time.monotonic()
    pending = {r['id']: r for r in manifest['rejected']
               if r['route'] == 'stage1_filtered' and r['id'] not in raw}
    size = built['album_size']
    raw_reasons = {i: buffer[i] for i in pending if i in buffer}
    if max_unresolved_fraction is not None:
        buf_cap = min(30, max(15, round(size * max_unresolved_fraction))) if max_unresolved_fraction > 0 else 0
        kept_ids = sorted(raw_reasons, key=lambda i: pending[i].get('stage1_rank', 10**9))[:buf_cap]
        reasons = {i: raw_reasons[i] for i in kept_ids}
    else:
        reasons = raw_reasons
    candidates = {p['id']: p for p in built['shortlist_packets']
                  if p['id'] in pending and p['id'] not in raw_reasons}
    slots = math.floor(fraction * size + .5)
    budget = min(15, math.ceil(size / 100)) if reference else 0
    if fraction:
        budget = min(budget, slots)
    selected = nominate(stage1_dir, built, candidates, manifest['auto_attributed'], raw, budget)
    selected_at = time.monotonic()
    if selected:
        judge([candidates[i] for i in selected])
    judged_at = time.monotonic()
    accepted = {i: name for i, name in selected.items()
                if confirmed(raw[i], candidates[i], built['compact_context'], name, guard)}
    additions = dict.fromkeys(accepted, 'reference_recovery')
    for i in candidates:
        if len(additions) >= slots:
            break
        additions.setdefault(i, 'extra_rank')
    reasons.update(additions)
    review = manifest['needs_review']
    for i, reason in reasons.items():
        name = accepted.get(i)
        row = dict(pending[i], tier='needs_review', route='uncertain', confidence='low',
                   folder='Company unresolved', primary_sponsors=[], secondary_sponsors=[],
                   meta_source='deferred_unassigned', review_reason=reason)
        if name:
            row.update(folder=name, primary_sponsors=[name], route='sponsor', confidence='high',
                       meta_source=reason, evidence=raw[i]['parsed'].get('evidence'),
                       crop_source=candidates[i]['crop_source'])
        review.append(row)
    if reasons:
        manifest['rejected'] = [r for r in manifest['rejected'] if r['id'] not in reasons]
        manifest['folder_counts']['needs_review'] = folder_counts(review)
        manifest['needs_review_unique_stacks'] = _assign_review_burst_stacks(review, stage1_dir)
    return dict(eligible=len(candidates), slots=slots, added=len(additions),
                buffer_added=len(reasons)-len(additions), call_budget=budget, checked=len(selected),
                named=len(accepted), errors=sum(bool(raw[i].get('error')) for i in selected),
                selection_seconds=selected_at-started, judgment_seconds=judged_at-selected_at,
                total_seconds=time.monotonic()-started)
