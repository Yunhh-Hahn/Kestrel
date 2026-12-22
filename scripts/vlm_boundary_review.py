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
    if len(set(band)) != len(band) or not set(band) <= set(tail_order):
        raise ValueError('Boundary must contain unique non-core photo IDs')
    if [i for i in tail_order if i in set(band)] != band:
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
    invalid = set(band)-set(hints)
    ordered_valid = sorted([i for i in band if i in hints], key=lambda i: not bool(hints[i]))
    slots = len(before & set(band))-len(before & invalid)
    selected = (before-set(band)) | (before & invalid) | set(ordered_valid[:slots])
    # Preserve protected and baseline ordering; promoted outsiders follow it.
    review = [i for i in baseline if i in selected] + [i for i in ordered_valid if i in selected and i not in before]
    return {'review_order': review, 'deferred_order': [i for i in tail_order if i not in selected],
            'evidence_name_hints': hints, 'invalid_or_missing': [i for i in band if i in invalid],
            'promoted': [i for i in band if i in selected-before],
            'displaced': [i for i in band if i in before-selected],
            'limits': ['Name hints are not company assignments.',
                       'Shared merchandise remains unresolved.',
                       'Exposed development; no calibrated confidence claim.']}
