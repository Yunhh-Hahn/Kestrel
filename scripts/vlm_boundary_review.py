"""Frozen local VLM evidence promotion within a preselected review boundary.

Callers must bind model outputs to source images, prompt, context and settings.
Missing or failed outputs preserve their original membership. Evidence names
are hints only; this stage never changes company assignments or shared routing.
"""
from select_context_review_queue import extract, matches


def rerank_boundary(protected, tail_order, review_budget, band, context, outputs):
    protected, tail_order, band = list(protected), list(tail_order), list(band)
    all_ids = protected + tail_order
    if len(set(all_ids)) != len(all_ids):
        raise ValueError('Protected and tail IDs must be unique and disjoint')
    if type(review_budget) is not int or not len(protected) <= review_budget <= len(all_ids):
        raise ValueError('Review budget must preserve the protected core')
    band_ids = set(band)
    if len(band_ids) != len(band) or not band_ids <= set(tail_order):
        raise ValueError('Boundary must contain unique non-core photo IDs')
    if [i for i in tail_order if i in band_ids] != band:
        raise ValueError('Boundary must preserve original tail order')
    baseline = protected + tail_order[:review_budget-len(protected)]
    before = set(baseline)
    entries = extract(context)
    hints = {}
    for image_id in band:
        row = outputs.get(image_id)
        if not isinstance(row, dict) or row.get('error'):
            continue
        parsed = row.get('parsed')
        if not isinstance(parsed, dict) or not isinstance(parsed.get('evidence'), str) or not parsed['evidence'].strip():
            continue
        hints[image_id] = [entry['name'] for entry in entries if matches(parsed['evidence'], entry)]
    invalid = band_ids-set(hints)
    ordered_valid = sorted([i for i in band if i in hints], key=lambda i: not bool(hints[i]))
    # Only valid decisions in the original review set free a slot for reranking.
    swappable = before.intersection(hints)
    selected = (before - swappable) | set(ordered_valid[:len(swappable)])
    # Preserve protected and baseline ordering; promoted outsiders follow it.
    review = [i for i in baseline if i in selected] + [i for i in ordered_valid if i in selected and i not in before]
    promoted, displaced = selected - before, before - selected
    return {'review_order': review, 'deferred_order': [i for i in tail_order if i not in selected],
            'evidence_name_hints': hints, 'invalid_or_missing': [i for i in band if i in invalid],
            'promoted': [i for i in band if i in promoted],
            'displaced': [i for i in band if i in displaced],
            'limits': ['Name hints are not company assignments.',
                       'Shared merchandise remains unresolved.',
                       'Exposed development; no calibrated confidence claim.']}
