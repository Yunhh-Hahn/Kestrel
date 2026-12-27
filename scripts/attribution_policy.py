"""Canonical sponsor eligibility, evidence guardrails and export destinations."""
from collections import Counter, defaultdict
import re

GUARD_FLAGS = ('override_used', 'host_guard_triggered', 'off_list_rejected')
_MAPPING_KINDS = {
    'name_equivalents': 'alias',
    'product_mappings': 'product_term',
    'project_mappings': 'project',
    'partner_display_mappings': 'partner_display',
}

INCIDENTAL_CUES = (
    'background', 'partially obscured', 'partially cut off', 'small logo',
    'distant', 'blurry', 'faint', 'tiny', 'sticker', 'stickers',
)

# Plural people, trophies, and host apparel alone say nothing about sponsor count.
_MULTI_SPONSOR_RE = re.compile(
    r'\b(?:multi[ -]?(?:sponsor|brand|logo)s?'
    r'|(?:sponsor|partner|brand|company|logo)s?[ -]+(?:wall|grid|list|lineup|collage|logos)'
    r'|(?:wall|grid|list|row|collage|array)[ -]+of[ -]+(?:(?:multiple|many|all|the|sponsor|company|brand)[ -]+)*'
    r'(?:logos|sponsors|brands|companies)'
    r'|all the sponsors'
    r'|(?:multiple|several|many|various|different|two|other|all|our)[ -]+'
    r'(?:(?:small|different|sponsor|company|brand)[ -]+)*(?:sponsors|logos|brands|companies)'
    r')\b', re.IGNORECASE,
)
# Require both multi-sponsor evidence and an explicit layout. A partial tier slide
# with two named sponsors can still have two primaries.
_GRID_LAYOUT_RE = re.compile(
    r'\b(?:grid|collage|(?:sponsor|partner|brand|company|logo)s?[ -]+wall|wall[ -]+of|all (?:the )?sponsors)\b',
    re.IGNORECASE,
)
_QUOTE_TRANSLATION = str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"', '‑': '-', '‐': '-'})
SHARED_GARMENT_CUES = ('tote bag', 'tote', 'totes', 't-shirt', 't-shirts', 'shirt', 'shirts', 'lanyard', 'lanyards')
_PRIMARY_SUBJECT_CUES = (
    'booth', 'booths', 'banner', 'standee', 'tablecloth', 'product', 'products', 'prize', 'prizes',
    'energy can', 'drink can', 'soda can', 'beverage can', 'aluminum can', 'red bull can', 'monster can',
    'pizza box', 'noodle', 'award', 'awards', 'trophy',
)
INDIVIDUAL_SCENE_CUES = _PRIMARY_SUBJECT_CUES + ('podium', 'slide', 'laptop', 'monitor')


def _compile_cue_re(terms):
    parts = [re.escape(t) for t in terms if t]
    if not parts:
        return None
    return re.compile(r'\b(?:' + '|'.join(parts) + r')\b', re.IGNORECASE)


_FAST_TRACK_VETO_RE = _compile_cue_re(INCIDENTAL_CUES + (
    'incidental', 'obscured', 'occluded', 'blurred', 'small logos', 'poster', 'posters',
    'grid', 'grids', 'sponsors', 'logos', 'shared merchandise', 'shared merch', 'sponsor board',
))
_SHARED_GARMENT_RE = _compile_cue_re(SHARED_GARMENT_CUES)
_PRIMARY_SUBJECT_RE = _compile_cue_re(_PRIMARY_SUBJECT_CUES)
_INDIVIDUAL_SCENE_RE = _compile_cue_re(INDIVIDUAL_SCENE_CUES)
# Meta fusion also checks substrings, including plural forms of each cue.
_BACKGROUND_RE = re.compile('|'.join(map(re.escape, INCIDENTAL_CUES)), re.IGNORECASE)


def has_guard_flags(row, *extra):
    """Check the common attribution guards plus any exclusions specific to this pass."""
    return any(row.get(key) for key in GUARD_FLAGS + extra)


def has_incidental_cue(evidence):
    text = str(evidence or '').lower()
    return any(cue in text for cue in INCIDENTAL_CUES)


def can_promote_visible(row):
    """An exemplar or face may corroborate a single high-confidence visible sponsor."""
    return (row.get('route') == 'sponsor' and len(row.get('primary_sponsors') or []) == 1
            and row.get('confidence') == 'high'
            and not any(row.get(k) for k in ('override_used', 'vgr_used', 'burst_only', 'collision'))
            and not has_incidental_cue(row.get('evidence')))


def direct_owners(packet):
    return {hit['owner'] for key in ('ocr_hits', 'product_hits') for hit in packet[key]}


def _evidence_text(text):
    return ' '.join(str(text).translate(_QUOTE_TRANSLATION).casefold().split())


def _has_multi_sponsor_evidence(text, cctx):
    """Match distinct complete names, taking the longest span when names overlap."""
    if _MULTI_SPONSOR_RE.search(text):
        return True
    hosts = _host_keys(cctx)
    names = {_evidence_text(sp) for sp in _roster_names(cctx)
             if len(canon_key(sp)) >= 3 and canon_key(sp) not in hosts}
    if len(names) < 2:
        return False
    alternatives = '|'.join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    matches = re.findall(r'(?<!\w)(?:' + alternatives + r')(?!\w)', text)
    return len(set(matches)) >= 2


def _host_cue_re(cctx):
    terms = set()
    for name in [*(cctx.get('host_names') or []), cctx.get('event') or '']:
        low = _evidence_text(name)
        if len(low) >= 2:
            terms.add(low)
        terms.update(tok for tok in re.findall(r'[a-z0-9]{3,}', low) if not tok.isdigit())
    return _compile_cue_re(sorted(terms))


_SPONSOR_STOP_TOKENS = {
    'the', 'and', 'for', 'with', 'inc', 'llc', 'ltd', 'corp', 'co', 'of', 'in', 'at', 'by',
    'solutions', 'technologies', 'technology', 'software', 'systems', 'group', 'labs', 'lab',
    'science', 'computing', 'engineering', 'university', 'society', 'club', 'chapter',
}
_SPECULATIVE_SPLIT_RE = re.compile(r'\b(?:likely|possibly|probably|appears\s+to\s+be|presumably|perhaps)\b', re.IGNORECASE)


def _shared_prefix_guard_info(cctx):
    """Identify tokens shared by >=2 sponsors or host_names, and each sponsor's distinctive tokens.

    100% event-agnostic: derived purely from user-supplied context.json.
    """
    sponsors = _roster_names(cctx)
    tok_counts = Counter()
    sp_tokens = {}
    for sp in sponsors:
        toks = set(re.findall(r'[a-z0-9]{2,}', str(sp).lower()))
        sp_tokens[sp] = toks
        for t in toks:
            if t not in _SPONSOR_STOP_TOKENS:
                tok_counts[t] += 1

    host_toks = set()
    for hn in cctx.get('host_names', []):
        host_toks.update(re.findall(r'[a-z0-9]{2,}', str(hn).lower()))

    shared_toks = {t for t, c in tok_counts.items() if c >= 2} | host_toks

    # Map aliases/products/projects/partners back to each sponsor as valid distinctive cues
    extra_by_sp = defaultdict(set)
    for mapping_key in _MAPPING_KINDS:
        for alias, target in (cctx.get(mapping_key) or {}).items():
            for t in re.findall(r'[a-z0-9]{3,}', str(alias).lower()):
                if t not in _SPONSOR_STOP_TOKENS and t not in shared_toks:
                    extra_by_sp[target].add(t)

    distinctive_by_sp = {}
    for sp, toks in sp_tokens.items():
        if toks & shared_toks:
            dist = {t for t in toks if len(t) >= 3 and t not in shared_toks and t not in _SPONSOR_STOP_TOKENS}
            dist |= extra_by_sp.get(sp, set())
            if dist:
                distinctive_by_sp[sp] = (toks & shared_toks, dist)
    return distinctive_by_sp


_NON_ALNUM_RE = re.compile(r'[^a-z0-9]+')
_UNSAFE_FOLDER_RE = re.compile(r'[/\\:*?"<>|]')


def canon_key(s):
    return _NON_ALNUM_RE.sub('', str(s).lower())


def normalize_ocr_term(text):
    return _NON_ALNUM_RE.sub(' ', text.lower()).strip()


def product_target_keys(context, canon_key_fn=canon_key):
    return {canon_key_fn(owner) for owner in (context.get('product_mappings') or {}).values()}


def needs_verification(row):
    """Only uncorroborated named Review decisions can enter the 9B verifier."""
    return (row.get('route') == 'sponsor' and bool(row.get('primary_sponsors'))
            and row.get('family_count', 0) == 0
            and not row.get('vgr_used') and not row.get('override_used'))


def verifier_evidence(packet, owner_key, canon_key_fn=canon_key):
    """Use the same OCR and visual evidence to select checks and protect against false rejections."""
    has_ocr = any(canon_key_fn(h['owner']) == owner_key for h in packet.get('ocr_hits', []))
    vis_z = next((float(v.get('z_score', 0.0)) for v in packet.get('visual_top5', [])
                  if canon_key_fn(v['owner']) == owner_key), -9.0)
    return has_ocr, vis_z


def _roster_names(ctx):
    """Accept both original context entries and compact strings, in prompt order."""
    sponsors = []
    seen = set()
    for group in (ctx.get('sponsors') or [], ctx.get('partners') or []):
        for item in group:
            name = item['name'] if isinstance(item, dict) else str(item)
            if name and name not in seen:
                seen.add(name)
                sponsors.append(name)
    return sponsors


def _organizers(ctx):
    organizers = list(ctx.get('organizer_names') or [])
    organizers.extend(name for name, role in (ctx.get('company_roles') or {}).items()
                      if str(role).lower() in ('organizer', 'host'))
    return organizers


def compact_context(ctx):
    """Extract only clean user-supplied event context fields (strip provenance/hashes/URLs)."""
    facts = []
    for f in ctx.get('event_facts', []):
        if isinstance(f, str):
            facts.append(f)
        elif isinstance(f, dict):
            stmt = f.get('statement', '')
            org = f.get('organization')
            subs = f.get('subjects', [])
            prefix = f"{'/'.join(subs)} -> {org}: " if org and subs else (f"{'/'.join(subs)}: " if subs else '')
            if prefix or stmt:
                facts.append(prefix + stmt)
    out = {
        'event': ctx.get('event', 'Event'),
        'sponsors': _roster_names(ctx),
        'host_names': ctx.get('host_names', []),
        'name_equivalents': ctx.get('name_equivalents', {}),
        'product_mappings': ctx.get('product_mappings', {}),
        'project_mappings': ctx.get('project_mappings', {}),
        'partner_display_mappings': ctx.get('partner_display_mappings', {}),
        'event_stations': ctx.get('event_stations', []),
        'event_facts': facts,
    }
    if ctx.get('opt_out_sponsors'):
        out['opt_out_sponsors'] = list(ctx['opt_out_sponsors'])
    if ctx.get('generic_ocr_stop'):
        out['generic_ocr_stop'] = [str(x).strip().lower() for x in ctx['generic_ocr_stop'] if str(x).strip()]
    organizers = _organizers(ctx)
    if organizers:
        out['organizer_names'] = organizers
    return out


def _host_keys(context):
    return {canon_key(n) for n in [*(context.get('host_names') or []), *_organizers(context)]}


def _sponsor_roster(context):
    """Build eligible destinations and block aliases in both directions."""
    blocked = _host_keys(context) | {'', 'everysponsor', 'companyunresolved'}
    blocked.update(canon_key(n) for n in context.get('opt_out_sponsors') or [])
    aliases = {canon_key(a): canon_key(n) for a, n in (context.get('name_equivalents') or {}).items()}
    blocked.update({name for alias, name in aliases.items() if alias and alias in blocked})
    blocked.update(alias for alias, name in aliases.items() if name in blocked)
    roster = {}
    for name in _roster_names(context):
        key = canon_key(name)
        if key not in blocked:
            roster.setdefault(key, name)
    return roster, blocked


def allowed_sponsors(context) -> frozenset[str]:
    """Canonical keys eligible for individual attribution."""
    roster, _ = _sponsor_roster(context)
    return frozenset(roster)


def allowed_sponsor_names(context) -> frozenset[str]:
    """Eligible destinations in their original spelling."""
    roster, _ = _sponsor_roster(context)
    return frozenset(roster.values())


def make_resolver(cctx):
    """Compile name, alias and product lookups against the eligible roster."""
    lookup, blocked = _sponsor_roster(cctx)
    for field in _MAPPING_KINDS:
        for alias, target in (cctx.get(field) or {}).items():
            key = canon_key(alias)
            owner = lookup.get(canon_key(target))
            if owner and key not in blocked:
                lookup.setdefault(key, owner)

    def resolve(name):
        return lookup.get(canon_key(name)) if isinstance(name, str) else None

    return resolve


def resolved_names(names, resolve):
    """Resolve sponsor names once, dropping duplicates in first-seen order."""
    return list(dict.fromkeys(sp for name in names if (sp := resolve(name))))


def _mapped_sponsors(evidence, mappings, resolve, min_length):
    """Find complete project or partner names, preserving the context's owner order."""
    matches = []
    for name, owner in mappings.items():
        term = str(name).strip()
        if len(term) >= min_length and re.search(r'\b' + re.escape(term.lower()) + r'\b', evidence):
            matches.append(owner)
    return resolved_names(matches, resolve)


def build_lexicon(cctx):
    """Build normalized exact-match lexicon from user-supplied event context."""
    resolve = make_resolver(cctx)
    entries = []
    seen = set()

    def add(term, target, kind):
        cn = resolve(target)
        if not cn or resolve(term) != cn:
            return
        norm = normalize_ocr_term(str(term))
        alnum = norm.replace(' ', '')
        if len(alnum) < 2:
            return
        key = (norm, cn)
        if key in seen:
            return
        seen.add(key)
        entries.append({'term': norm, 'alnum': alnum, 'owner': cn, 'kind': kind})

    for s in _roster_names(cctx):
        add(s, s, 'sponsor')
    for field, kind in _MAPPING_KINDS.items():
        for alias, target in cctx.get(field, {}).items():
            add(alias, target, kind)
    return entries


def _eligible_owner(owner, cctx):
    return (owner in allowed_sponsor_names(cctx)
            and canon_key(owner) not in ('organizer', 'host', canon_key(cctx.get('event', ''))))


def apply_guardrails(parsed, packet, cctx):
    """Apply deterministic post-VLM canonicalization, off-list rejection, host guard, safety floor, and tiering."""
    conf = 'low'
    host_guard = off_list_rejected = False

    def decision(tier, route, folder=None, *, primary=(), secondary=(), corroborated=False, **details):
        # Read the final confidence and guard outcomes at the point of decision.
        return {
            'tier': tier,
            'route': route,
            'confidence': conf,
            'primary_sponsors': list(primary),
            'secondary_sponsors': list(secondary),
            'folder': folder,
            'override_used': route == 'safety_floor_override',
            'host_guard_triggered': host_guard,
            'off_list_rejected': off_list_rejected,
            'corroborated': corroborated,
            **details,
        }

    if not isinstance(parsed, dict):
        return decision('invalid', 'invalid')

    resolve = make_resolver(cctx)
    route = parsed.get('route', 'uncertain')
    conf = parsed.get('confidence', 'low')
    ev = str(parsed.get('evidence', '')).strip()
    ev_low = ev.lower()
    shared_text = _evidence_text(ev)
    has_multi = _has_multi_sponsor_evidence(shared_text, cctx)
    host_re = _host_cue_re(cctx)
    has_host = bool(host_re and host_re.search(shared_text))
    raw_primary = parsed.get('primary_sponsors', [])
    raw_secondary = parsed.get('secondary_sponsors', [])
    if any(not isinstance(group, list) or not all(isinstance(n, str) for n in group)
           for group in (raw_primary, raw_secondary)):
        return decision('invalid', 'invalid')

    primary = resolved_names(raw_primary, resolve)
    secondary = [sp for sp in resolved_names(raw_secondary, resolve) if sp not in primary]
    rejected = {canon_key(name) for name in raw_primary + raw_secondary if not resolve(name)}
    # A rejected secondary must not disqualify a valid primary as a Ready anchor.
    if not primary:
        host_guard = bool(rejected & _host_keys(cctx))
        off_list_rejected = bool(rejected)

    # A full grid is a shared subject even when displayed on a slide or screen,
    # unless a speaker/podium/workshop subject with one named sponsor takes precedence.
    has_speaker_subject = bool(re.search(r'\b(?:podium|speaker|presenter|workshop)\b', shared_text))
    if (route == 'sponsor' and has_multi and _GRID_LAYOUT_RE.search(shared_text)
            and not _PRIMARY_SUBJECT_RE.search(shared_text)
            and not (len(primary) == 1 and has_speaker_subject)):
        route = 'every_sponsor'
        primary = []

    if route == 'every_sponsor' and has_host and not has_multi:
        route = 'none'
        primary = []
        secondary = []
        host_guard = True

    if route == 'sponsor' and not primary and not secondary and rejected:
        route = 'none'

    # A shared prefix needs a distinctive cue in factual evidence or OCR.
    if route == 'sponsor' and primary:
        dist_info = _shared_prefix_guard_info(cctx)
        if dist_info:
            ev_factual = _SPECULATIVE_SPLIT_RE.split(ev_low, maxsplit=1)[0]
            ev_fact_toks = set(re.findall(r'[a-z0-9]{2,}', ev_factual))
            ocr_text_low = ' '.join(str(line).lower() for line in packet.get('ocr_lines', []))
            ocr_toks = set(re.findall(r'[a-z0-9]{2,}', ocr_text_low))
            kept_primary = []
            for sp in primary:
                if sp in dist_info:
                    sp_shared, sp_dist = dist_info[sp]
                    cites_shared = bool(ev_fact_toks & sp_shared)
                    has_dist_ev = bool(ev_fact_toks & sp_dist) or any(d in ev_factual for d in sp_dist if len(d) >= 4)
                    has_dist_ocr = bool(ocr_toks & sp_dist)
                    if cites_shared and not has_dist_ev and not has_dist_ocr:
                        host_guard = True
                        continue
                kept_primary.append(sp)
            primary = kept_primary
            if not primary and not secondary:
                route = 'none'

    # A shared reference corroborates host merchandise only with a visible brand.
    if (route == 'sponsor' and primary and _SHARED_GARMENT_RE.search(shared_text)
            and not _INDIVIDUAL_SCENE_RE.search(shared_text)):
        if has_multi:
            route = 'every_sponsor'
        elif has_host and packet.get('shared_hits'):
            if any(re.search(r'(?<!\w)' + re.escape(_evidence_text(sp)) + r'(?!\w)', shared_text)
                   for sp in primary):
                route = 'every_sponsor'
            else:
                route = 'none'
                host_guard = True

    if route == 'sponsor' and not primary and secondary:
        return decision('needs_review', 'sponsor_incidental', secondary[0], secondary=secondary)

    if route == 'sponsor' and not primary:
        route = 'uncertain'
        conf = 'low'

    # Recover exact project names quoted in the visible evidence.
    if route in ('none', 'uncertain') and ev_low and cctx.get('project_mappings'):
        matched_proj_sponsors = _mapped_sponsors(ev_low, cctx['project_mappings'], resolve, min_length=5)
        if matched_proj_sponsors:
            route = 'sponsor'
            primary = matched_proj_sponsors
            if conf == 'low':
                conf = 'medium'

    # Resolve a distinct partner display without inferring ownership from a sponsor grid.
    if (
        route in ('every_sponsor', 'none', 'uncertain')
        and ev_low
        and cctx.get('partner_display_mappings')
        and not has_multi
    ):
        display_cue = bool(re.search(r'\b(?:best\s+use|booth|display|panel|banner|table|prize|challenge|track|slide)\b', ev_low))
        if display_cue:
            matched_partner_sponsors = _mapped_sponsors(
                ev_low, cctx['partner_display_mappings'], resolve, min_length=4,
            )
            if matched_partner_sponsors:
                if conf == 'low' or (conf == 'high' and route in ('none', 'uncertain')):
                    conf = 'medium'
                route = 'sponsor'
                primary = matched_partner_sponsors

    # Keep exact Stage 1 OCR and strong product matches in Review.
    sf = packet.get('safety_floor', {})
    if route == 'none':
        sf_sp = resolved_names(sf.get('sponsors', []), resolve) if sf.get('eligible') else []
        if sf_sp:
            return decision('needs_review', 'safety_floor_override', sf_sp[0], primary=sf_sp, corroborated=True)
        return decision('rejected', 'none')

    if route == 'every_sponsor':
        corroborated = has_multi or bool(packet.get('shared_hits'))
        tier = 'auto_attributed' if conf == 'high' and corroborated else 'needs_review'
        return decision(tier, route, 'Every sponsor', secondary=secondary, corroborated=corroborated)

    if route == 'sponsor' and primary:
        # Uncertainty-aware consensus gating for high-trust auto_attributed tier:
        # Gate on objective multi-signal family count F(top1), visual/product agreement,
        # absence of multi-brand collision (X), background wording, or burst-only link (L).
        top_owner = primary[0]
        fam_counts = packet.get('family_counts')
        if fam_counts is not None:
            f_top = int(fam_counts.get(top_owner, 0))
            other_strong = any(k != top_owner and int(v) >= 2 for k, v in fam_counts.items())
        else:
            has_ocr = any(h['owner'] == top_owner and h.get('alnum_len', 4) >= 4 for h in packet.get('ocr_hits', []))
            has_prod = any(p['owner'] == top_owner for p in packet.get('product_hits', []))
            has_vis = any(v['owner'] == top_owner and v.get('z_score', 0.0) >= 2.0 for v in packet.get('visual_top5', [])[:3])
            f_top = (2 if has_ocr else 0) + (1 if has_prod else 0) + (1 if has_vis else 0)
            other_strong = False

        vtop = packet.get('visual_top5', [])
        vis_top1 = vtop[0]['owner'] if vtop else None
        vis_z = next((float(v.get('z_score', 0.0)) for v in vtop if v['owner'] == top_owner), -9.0)
        prod_sim = max((float(p.get('similarity', 0.0)) for p in packet.get('product_hits', []) if p['owner'] == top_owner), default=0.0)
        agrees_top1 = (vis_top1 == top_owner) or (packet.get('fused_top1') == top_owner)

        is_bg_wording = bool(_BACKGROUND_RE.search(ev_low))
        has_collision = (len(primary) > 1) or other_strong
        is_burst_only = bool(packet.get('burst_only'))

        strong_consensus = (f_top >= 2) or (prod_sim >= 0.72) or (agrees_top1 and vis_z >= 2.5)
        tier = (
            'auto_attributed'
            if (conf == 'high' and strong_consensus and not is_bg_wording and not has_collision and not is_burst_only)
            else 'needs_review'
        )
        return decision(tier, route, top_owner, primary=primary, secondary=secondary,
                        corroborated=strong_consensus, family_count=f_top, collision=has_collision,
                        burst_only=is_burst_only)

    return decision('needs_review', 'uncertain', primary[0] if primary else 'Company unresolved',
                    primary=primary, secondary=secondary)


def safe_folder_name(name):
    return _UNSAFE_FOLDER_RE.sub('_', str(name)).strip() or 'Unknown'


def sponsor_folders(row):
    """Distinct destinations for one photo. Shared merchandise has a single destination."""
    primary = row.get('primary_sponsors') or []
    if (not primary and row.get('route') not in ('uncertain', 'every_sponsor', 'sponsor_incidental')
            and any(canon_key(row.get('folder')) == canon_key(sp) for sp in row.get('secondary_sponsors') or [])):
        # Older manifests copied the first incidental mark into folder.
        return ['Company unresolved']
    if row.get('route') in ('sponsor', 'rep_face_match') and len(primary) > 1:
        return list(dict.fromkeys(primary))
    return [row.get('folder') or 'Company unresolved']


def folder_counts(rows):
    """Count memberships. A photo in two folders still counts once in its tier."""
    return dict(Counter(name for row in rows for name in sponsor_folders(row)))
