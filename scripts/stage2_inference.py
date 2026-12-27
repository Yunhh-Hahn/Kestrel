"""Stage 2 MLX inference and judgment storage. Model dependencies load on demand."""
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

LINEUP_JSON_SCHEMA = {
    'type': 'object',
    'properties': {
        'crop_marks': {'type': 'string', 'minLength': 1, 'maxLength': 160},
        'choice': {'type': 'string', 'enum': ['A', 'B', 'C', 'D', 'E']},
        'distinguishing_feature': {'type': 'string', 'minLength': 1, 'maxLength': 120},
    },
    'required': ['crop_marks', 'choice', 'distinguishing_feature'],
    'additionalProperties': False,
}

JSON_SCHEMA = {
    'type': 'object',
    'properties': {
        'evidence': {'type': 'string', 'minLength': 1, 'maxLength': 180},
        'route': {'type': 'string', 'enum': ['sponsor', 'every_sponsor', 'uncertain', 'none']},
        'primary_sponsors': {
            'type': 'array',
            'items': {'type': 'string', 'minLength': 1, 'maxLength': 80},
            'maxItems': 3,
        },
        'secondary_sponsors': {
            'type': 'array',
            'items': {'type': 'string', 'minLength': 1, 'maxLength': 80},
            'maxItems': 3,
        },
        'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
    },
    'required': ['evidence', 'route', 'primary_sponsors', 'secondary_sponsors', 'confidence'],
    'additionalProperties': False,
}


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _publish_json(path, obj, *, replace):
    path = Path(path)
    temp = tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False,
    )
    try:
        with temp:
            json.dump(obj, temp, indent=2, ensure_ascii=False)
            temp.write('\n')
        if replace:
            os.replace(temp.name, path)
        else:
            os.link(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def write_json_excl(path, obj):
    """Publish a complete result, raising FileExistsError if another writer won."""
    _publish_json(path, obj, replace=False)


def write_json_atomic(path, obj):
    """Publish a complete reusable cache entry, replacing any previous version."""
    _publish_json(path, obj, replace=True)


_PASS_2A = ('2a', '2.5_rescue', 'deferred_recheck', 'reference_recovery')
_JUDGMENT_PASSES = (*_PASS_2A, 'verify_9b', 'escalate_9b')


def _validate_text(value, field, rule):
    if (not isinstance(value, str) or not value.strip()
            or ('enum' in rule and value not in rule['enum'])
            or ('maxLength' in rule and len(value) > rule['maxLength'])):
        raise ValueError(f'Invalid judgment field: {field}')


def _validate_response(parsed, schema):
    """Check the flat text and string-array contracts used by the two decoders."""
    if not isinstance(parsed, dict) or parsed.keys() != schema['properties'].keys():
        raise ValueError('Judgment schema keys mismatch')
    for field, rule in schema['properties'].items():
        value = parsed[field]
        if rule['type'] == 'array':
            if not isinstance(value, list) or len(value) > rule['maxItems']:
                raise ValueError(f'Invalid judgment array: {field}')
            for name in value:
                _validate_text(name, field, rule['items'])
        else:
            _validate_text(value, field, rule)


def _validate_lineup(rec):
    # Historical VGR caches contain two resolved picks, not individual raw answers.
    picks = rec.get('picks')
    if (not isinstance(picks, list) or len(picks) != 2
            or not all(isinstance(p, str) and p.strip() for p in picks)):
        raise ValueError('Invalid lineup picks')
    agreed = picks[0] if picks[0] == picks[1] and picks[0] != 'NONE' else None
    if 'lineup_pick' not in rec or rec['lineup_pick'] != agreed:
        raise ValueError('Inconsistent lineup_pick')
    _validate_text(rec.get('crop_marks'), 'crop_marks', LINEUP_JSON_SCHEMA['properties']['crop_marks'])


def _finite_number(value):
    # A JSON integer may be too large to convert to a float.
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def validate_judgment_record(rec, pass_label='2a', *, expected_id=None, expected_cache_key=None):
    """Return the original record or raise ValueError without echoing untrusted output.

    Pass the expected photo and actual lookup key on cache reads (including legacy
    keys). Fresh responses use {'parsed': ...}. Use vgr_response for each tile
    order and vgr_lineup for the resulting pair. Older 4B rows lack pass and margins.
    """
    if not isinstance(rec, dict):
        raise ValueError('Expected a judgment record')
    if pass_label not in (*_JUDGMENT_PASSES, 'vgr_response', 'vgr_lineup'):
        raise ValueError('Unknown judgment pass')
    # All ordinary 4B queues share a cache key and response contract.
    if rec.get('pass') is not None and rec['pass'] != pass_label:
        if pass_label not in _PASS_2A or rec['pass'] not in _PASS_2A:
            raise ValueError('Judgment pass mismatch')
    for field, expected in (('id', expected_id), ('cache_key', expected_cache_key)):
        if field in rec and (not isinstance(rec[field], str) or not rec[field].strip()):
            raise ValueError(f'Invalid judgment {field}')
        if expected is not None and rec.get(field) != expected:
            raise ValueError(f'Judgment {field} mismatch')
    if 'seconds' in rec and (not _finite_number(rec['seconds']) or rec['seconds'] < 0):
        raise ValueError('Invalid judgment seconds')
    if pass_label == 'vgr_lineup':
        _validate_lineup(rec)
    else:
        schema = LINEUP_JSON_SCHEMA if pass_label == 'vgr_response' else JSON_SCHEMA
        _validate_response(rec.get('parsed'), schema)

    margins = rec.get('logprob_margins')
    if margins is not None:
        if not isinstance(margins, dict):
            raise ValueError('Invalid logprob_margins')
        for field in ('route_sponsor_vs_none', 'conf_high_vs_medium'):
            value = margins.get(field)
            if value is not None and not _finite_number(value):
                raise ValueError(f'Invalid logprob_margins.{field}')
    return rec


def release_model(*objs):
    """Detach lingering prefix caches, collect cycles and free idle MLX allocations.

    Callers must drop their own model/processor references and cache dictionaries
    first. A local prefix cache (e.g. the last 9B pc) may be passed here directly.
    """
    for obj in objs:
        if isinstance(obj, StaticSystemPrefixCache):
            obj.model = obj.processor = obj.compiled_decode = None
            obj.base_cache = obj.sys_pos = None
        del obj
    del objs
    gc.collect()
    clear = getattr(sys.modules.get('mlx.core'), 'clear_cache', None)
    if clear is not None:
        clear()


def _maybe_clear_mlx_cache(mx, call_count, every=25, soft_limit_bytes=10 << 30, force=False):
    """Release MLX Metal allocator buffers periodically or under memory pressure."""
    if force or (every > 0 and call_count > 0 and call_count % every == 0):
        mx.clear_cache()
        return
    try:
        if mx.get_active_memory() >= soft_limit_bytes:
            mx.clear_cache()
    except Exception:
        pass


# Benchmark only. On 12 interleaved 2024 photos (LoRA BF16, lowpowermode 0),
# 8-bit vision matched 9/12 routes + primaries at 10.068 vs 9.972 s/photo.
# Compiled decode matched 12/12 at 9.663 s/photo (+3.20%, below the 5% gate).
def quantize_vision_tower_8bit(model, mx):
    """Quantize only compatible dense vision projections, returning the number converted."""
    import mlx.nn as nn

    tower = getattr(model, 'vision_tower', None)
    if tower is None:
        return 0
    converted = 0

    def eligible(path, layer):
        nonlocal converted
        if (isinstance(layer, nn.Linear) and not isinstance(layer, nn.QuantizedLinear)
                and not hasattr(layer, 'scales') and layer.weight.shape[-1] % 64 == 0):
            converted += 1
            return True
        return False

    nn.quantize(tower, bits=8, group_size=64, class_predicate=eligible)
    mx.eval(tower.parameters())
    return converted


def _compile_single_token_decode(lm, mx, vlm_cache, base_cache):
    """Experimental Qwen3.5 decode. Pass recurrent state and KV buffers through the graph.

    Python mutations only run at trace time. Keep KV capacity fixed within a block,
    mask unused slots, and pass the actual cursor and M-RoPE positions as arrays.
    """
    if any(type(c) not in (vlm_cache.KVCache, vlm_cache.ArraysCache) for c in base_cache):
        raise ValueError('Compiled decode requires KVCache and ArraysCache')
    is_kv = [isinstance(c, vlm_cache.KVCache) for c in base_cache]

    class DecodeKV(vlm_cache.KVCache):
        def make_mask(self, *args, **kwargs):
            return (mx.arange(self.keys.shape[2]) <= self.cursor)[None, None, None, :]

        def update_and_fetch(self, keys, values):
            self.keys = mx.slice_update(self.keys, keys, self.cursor, axes=(2,))
            self.values = mx.slice_update(self.values, values, self.cursor, axes=(2,))
            return self.keys, self.values

    @mx.compile
    def step(token, cursor, positions, states):
        layers = []
        for kv, state in zip(is_kv, states):
            if kv:
                layer = DecodeKV()
                layer.cursor = cursor
            else:
                layer = vlm_cache.ArraysCache(size=len(state))
            layer.state = state
            layers.append(layer)
        logits = lm(token, cache=layers, position_ids=positions).logits[:, -1, :]
        return logits, [c.state for c in layers]

    def decode(token, cache, rope_deltas):
        offset = cache[lm.model.fa_idx].offset
        states = []
        for kv, layer in zip(is_kv, cache):
            if kv:
                layer.prefix_cache_reserve(offset + 1)
                states.append((layer.keys, layer.values))
            else:
                states.append(layer.state)
        positions = mx.broadcast_to(offset + rope_deltas, (3, 1, 1))
        logits, updated = step(token, mx.array([offset]), positions, states)
        for kv, layer, state in zip(is_kv, cache, updated):
            layer.state = state
            if kv:
                layer.offset = offset + 1
        return logits

    return decode


class StaticSystemPrefixCache:
    """Prefill a static system prompt ONCE per album and clone its KV/recurrent state per photo.

    Computes exact full-length M-RoPE position_ids ([sys_pos, user_pos + prefix_len]) so
    output is mathematically identical to uncached full-prompt prefill while skipping ~630
    static system tokens on every photo (~1.5-1.6x faster on Qwen3.5-4B and Qwen3.5-9B).
    """

    USER_TURN_MARKER = '<|im_start|>user\n'

    def __init__(self, model, processor, system_text, enable_thinking, sys_prefix, base_cache, sys_pos, prefix_len, mx, vlm_cache, apply_fn, prepare_fn, generate_fn):
        self.model = model
        self.processor = processor
        self.system_text = system_text
        self.enable_thinking = enable_thinking
        self.sys_prefix = sys_prefix
        self.base_cache = base_cache
        self.sys_pos = sys_pos
        self.prefix_len = prefix_len
        self.mx = mx
        self.vlm_cache = vlm_cache
        self.apply_chat_template = apply_fn
        self.prepare_inputs = prepare_fn
        self.generate_fn = generate_fn
        self.compiled_decode = None

    @classmethod
    def try_build(cls, model, processor, system_text, enable_thinking=False):
        """Return a StaticSystemPrefixCache for supported M-RoPE VLMs, or None to fall back."""
        lm = getattr(model, 'language_model', None)
        if lm is None or not hasattr(lm, 'get_rope_index'):
            return None
        try:
            import mlx.core as mx
            from mlx_vlm import generate as generate_fn, prepare_inputs as prepare_fn
            from mlx_vlm.models import cache as vlm_cache
            from mlx_vlm.prompt_utils import apply_chat_template as apply_fn

            tok = getattr(processor, 'tokenizer', processor)
            dummy = apply_fn(
                processor, model.config,
                [{'role': 'system', 'content': system_text}, {'role': 'user', 'content': 'M'}],
                num_images=1, enable_thinking=enable_thinking,
            )
            if cls.USER_TURN_MARKER not in dummy:
                return None
            sys_prefix = dummy[:dummy.index(cls.USER_TURN_MARKER)]
            sys_ids = mx.array([tok.encode(sys_prefix, add_special_tokens=False)])
            prefix_len = int(sys_ids.shape[1])
            if prefix_len < 16:
                return None
            base_cache = vlm_cache.make_prompt_cache(lm)
            lm_out = lm(sys_ids, cache=base_cache)
            mx.eval(lm_out.logits, *[c.state for c in base_cache])
            sys_pos = mx.broadcast_to(mx.arange(prefix_len, dtype=mx.int32)[None, None, :], (3, 1, prefix_len))
            return cls(
                model, processor, system_text, enable_thinking, sys_prefix,
                base_cache, sys_pos, prefix_len, mx, vlm_cache, apply_fn, prepare_fn, generate_fn,
            )
        except Exception:
            return None

    def clone_cache(self):
        cloned = []
        for c in self.base_cache:
            if isinstance(c, self.vlm_cache.KVCache):
                nc = self.vlm_cache.KVCache()
                k, v = c.state
                nc.keys = self.mx.array(k)
                nc.values = self.mx.array(v)
                nc.offset = c.offset
                cloned.append(nc)
            elif isinstance(c, self.vlm_cache.ArraysCache):
                nc = self.vlm_cache.ArraysCache(size=len(c.cache))
                nc.cache = [self.mx.array(x) if x is not None else None for x in c.cache]
                cloned.append(nc)
            else:
                cloned.append(copy.deepcopy(c))
        return cloned

    def generate(self, images, user_text, *, temperature, max_tokens, seed, logits_processors):
        full = self.apply_chat_template(
            self.processor, self.model.config,
            [{'role': 'system', 'content': self.system_text}, {'role': 'user', 'content': user_text}],
            num_images=len(images), enable_thinking=self.enable_thinking,
        )
        if not full.startswith(self.sys_prefix):
            self.mx.random.seed(seed)
            return self.generate_fn(
                self.model, self.processor, full,
                image=images, temperature=temperature, max_tokens=max_tokens,
                logits_processors=logits_processors, verbose=False,
            )
        suffix = full[len(self.sys_prefix):]
        inputs = self.prepare_inputs(
            self.processor, images=images, prompts=suffix,
            image_token_index=self.model.config.image_token_index,
        )
        u_ids = inputs['input_ids']
        grid = inputs.get('image_grid_thw')
        u_pos, r_deltas = self.model.language_model.get_rope_index(u_ids, grid, None, None)
        full_pos = self.mx.concatenate([self.sys_pos, u_pos + self.prefix_len], axis=-1)
        self.mx.random.seed(seed)
        if temperature == 0.0 and logits_processors:
            llg_lp = next(
                (lp for lp in logits_processors if getattr(lp, 'grammar', None) and getattr(lp, 'llg_tokenizer', None)),
                None,
            )
            if llg_lp is not None:
                probe = next((lp for lp in logits_processors if isinstance(lp, LogProbMarginProbe)), None)
                return self._generate_jump_forward(
                    u_ids, inputs, full_pos, r_deltas,
                    max_tokens=max_tokens, llg_lp=llg_lp, probe=probe,
                )
        return self.generate_fn(
            self.model, self.processor, suffix,
            input_ids=u_ids,
            pixel_values=inputs.get('pixel_values'),
            mask=inputs.get('attention_mask'),
            image_grid_thw=grid,
            position_ids=full_pos,
            rope_deltas=r_deltas,
            prompt_cache=self.clone_cache(),
            temperature=temperature,
            max_tokens=max_tokens,
            logits_processors=logits_processors,
            verbose=False,
        )

    def _prefill_jump_forward(self, u_ids, inputs_embeds, full_pos, r_deltas):
        """Return last-token logits and the matching, exactly-once prefilled cache."""
        lm = self.model.language_model
        kwargs = dict(inputs_embeds=inputs_embeds, position_ids=full_pos, rope_deltas=r_deltas)
        cache = self.clone_cache()
        try:
            out = lm(u_ids, cache=cache, skip_logits=True, return_hidden=True, **kwargs)
        except TypeError as exc:
            # Only retry models that reject one of the optional prefill keywords.
            if not any(f"unexpected keyword argument '{key}'" in str(exc)
                       for key in ('skip_logits', 'return_hidden')):
                raise
        else:
            if getattr(out, 'logits', None) is not None:
                return out.logits[:, -1, :], cache
            hidden = getattr(out, 'hidden_states', None)
            if hidden is not None and len(hidden):
                last_h = hidden[-1][:, -1:, :]
                if getattr(getattr(lm, 'args', None), 'tie_word_embeddings', False):
                    return lm.model.embed_tokens.as_linear(last_h)[:, 0, :], cache
                if hasattr(lm, 'lm_head'):
                    return lm.lm_head(last_h)[:, 0, :], cache

        # Even an unsuccessful call may have advanced KV and recurrent state.
        cache = self.clone_cache()
        out = lm(u_ids, cache=cache, **kwargs)
        return out.logits[:, -1, :], cache

    def _generate_jump_forward(self, u_ids, inputs, full_pos, r_deltas, *, max_tokens, llg_lp, probe=None):
        """Greedy prefix-cached decode using llguidance compute_ff_tokens() multi-token extend."""
        from types import SimpleNamespace
        import llguidance as llg
        import llguidance.numpy
        from mlx_vlm.structured import _apply_llguidance_mask

        mx = self.mx
        lm = self.model.language_model
        tok = getattr(self.processor, 'tokenizer', self.processor)
        raw_eos = getattr(tok, 'eos_token_ids', None)
        if raw_eos is None:
            raw_eos = getattr(tok, 'eos_token_id', None)
        eos_ids = {raw_eos} if isinstance(raw_eos, int) else set(raw_eos or [])

        t_prefill = time.monotonic()
        emb = self.model.get_input_embeddings(
            u_ids, inputs.get('pixel_values'),
            mask=inputs.get('attention_mask'), image_grid_thw=inputs.get('image_grid_thw'),
        )
        logits, cache = self._prefill_jump_forward(u_ids, emb.inputs_embeds, full_pos, r_deltas)
        mx.eval(logits)
        prefill_s = max(1e-6, time.monotonic() - t_prefill)

        matcher = llg.LLMatcher(llg_lp.llg_tokenizer, llg_lp.grammar)
        vocab_size = llg_lp.llg_tokenizer.vocab_size
        bitmask_mx = mx.full((1, (vocab_size + 31) // 32), -1, dtype=mx.int32)
        mx.eval(bitmask_mx)
        bitmask_np = np.array(bitmask_mx, copy=False)

        generated = []
        ff_skipped = 0
        t_gen = time.monotonic()

        def decode(chunk):
            ids = mx.array([chunk], dtype=mx.int32)
            if len(chunk) == 1 and self.compiled_decode is not None:
                return self.compiled_decode(ids, cache, r_deltas)
            return lm(ids, cache=cache).logits[:, -1, :]

        while len(generated) < max_tokens and not matcher.is_stopped():
            ff = matcher.compute_ff_tokens()
            if ff:
                ff = list(ff[: max_tokens - len(generated)])
                if not matcher.consume_tokens(ff):
                    raise ValueError(f'llguidance consume_tokens failed: {matcher.get_error()}')
                generated.extend(ff)
                if probe is not None:
                    probe.advance_tail(ff)
                if matcher.is_stopped() or len(generated) >= max_tokens:
                    ff_skipped += len(ff)
                    break
                ff_skipped += max(0, len(ff) - 1)
                logits = decode(ff)
                continue

            if probe is not None and generated:
                probe.inspect_logits(logits)
            llguidance.numpy.fill_next_token_bitmask(matcher, bitmask_np, 0)
            masked = _apply_llguidance_mask(logits, bitmask_mx)
            next_tok = int(mx.argmax(masked, axis=-1).item())
            if next_tok in eos_ids:
                break
            if not matcher.consume_token(next_tok):
                raise ValueError(f'llguidance consume_token failed: {matcher.get_error()}')
            generated.append(next_tok)
            if probe is not None:
                probe.advance_tail([next_tok])
            if matcher.is_stopped() or len(generated) >= max_tokens:
                break
            ff_after = matcher.compute_ff_tokens()
            if ff_after:
                ff_after = list(ff_after[: max_tokens - len(generated)])
                if not matcher.consume_tokens(ff_after):
                    raise ValueError(f'llguidance consume_tokens failed: {matcher.get_error()}')
                generated.extend(ff_after)
                if probe is not None:
                    probe.advance_tail(ff_after)
                ff_skipped += len(ff_after)
                if matcher.is_stopped() or len(generated) >= max_tokens:
                    break
                chunk = [next_tok] + ff_after
            else:
                chunk = [next_tok]
            logits = decode(chunk)

        gen_s = max(1e-6, time.monotonic() - t_gen)
        prompt_toks = int(u_ids.shape[1])
        return SimpleNamespace(
            text=tok.decode(generated, skip_special_tokens=True),
            prompt_tokens=prompt_toks,
            generation_tokens=len(generated),
            prompt_tps=prompt_toks / prefill_s,
            generation_tps=len(generated) / gen_s,
            ff_tokens_skipped=ff_skipped,
        )


class LogProbMarginProbe:
    """Zero-overhead read-only logits processor recording continuous route & confidence log-prob margins.

    Inspects the raw unmasked logits at the exact decode step immediately after `"route": "` and
    `"confidence": "`, computes softmax probabilities and log-odds margins (e.g.,
    `log P("sponsor") - log P("none")` and `log P("high") - log P("medium")`), and returns `logits`
    100% unmodified. Zero extra forward passes and zero effect on generated tokens.
    """

    ROUTE_LABELS = ('sponsor', 'none', 'uncertain', 'every_sponsor')
    CONF_LABELS = ('high', 'medium', 'low')

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.route_token_ids = self._first_token_map(self.ROUTE_LABELS)
        self.conf_token_ids = self._first_token_map(self.CONF_LABELS)
        self._tail = []
        self._seen_first = False
        self.route_probs = None
        self.route_sponsor_vs_none = None
        self.conf_probs = None
        self.conf_high_vs_medium = None

    def _first_token_map(self, labels):
        out = {}
        for lbl in labels:
            ids = self.tokenizer.encode(lbl, add_special_tokens=False)
            if ids:
                out[lbl] = int(ids[0])
        return out

    @staticmethod
    def _extract_softmax(logits, token_map):
        if not token_map:
            return None, {}
        vec = logits[-1] if getattr(logits, 'ndim', 1) == 2 else logits
        raw_vals = {}
        for lbl, tid in token_map.items():
            v = float(vec[tid])
            if math.isfinite(v):
                raw_vals[lbl] = v
        if not raw_vals:
            return None, {}
        m = max(raw_vals.values())
        exps = {k: math.exp(v - m) for k, v in raw_vals.items()}
        z = sum(exps.values()) or 1.0
        probs = {k: round(v / z, 6) for k, v in exps.items()}
        return raw_vals, probs

    def advance_tail(self, token_ids):
        self._tail.extend(int(t) for t in token_ids)
        if len(self._tail) > 10:
            self._tail = self._tail[-10:]

    def inspect_logits(self, logits):
        try:
            tail_txt = self.tokenizer.decode(self._tail)
            if self.route_probs is None and (tail_txt.endswith('"route": "') or tail_txt.endswith('"route":"')):
                raw_vals, probs = self._extract_softmax(logits, self.route_token_ids)
                if probs:
                    self.route_probs = probs
                    if 'sponsor' in raw_vals and 'none' in raw_vals:
                        self.route_sponsor_vs_none = round(raw_vals['sponsor'] - raw_vals['none'], 4)
            elif self.conf_probs is None and (tail_txt.endswith('"confidence": "') or tail_txt.endswith('"confidence":"')):
                raw_vals, probs = self._extract_softmax(logits, self.conf_token_ids)
                if probs:
                    self.conf_probs = probs
                    if 'high' in raw_vals and 'medium' in raw_vals:
                        self.conf_high_vs_medium = round(raw_vals['high'] - raw_vals['medium'], 4)
        except Exception:
            pass

    def __call__(self, input_ids, logits):
        if not self._seen_first:
            self._seen_first = True
            return logits
        try:
            last_id = int(input_ids[-1, -1]) if getattr(input_ids, 'ndim', 1) == 2 else int(input_ids[-1])
            self.advance_tail([last_id])
            self.inspect_logits(logits)
        except Exception:
            pass
        return logits

    def summary(self):
        return {
            'route_sponsor_vs_none': self.route_sponsor_vs_none,
            'route_probs': self.route_probs,
            'conf_high_vs_medium': self.conf_high_vs_medium,
            'conf_probs': self.conf_probs,
        }


def lora_adapter_provenance(lora_adapter_path, lora_alpha):
    """Exact run metadata, kept separate from the legacy rounded cache settings."""
    path = Path(lora_adapter_path).resolve(strict=True)
    companion = path.with_suffix('.json').read_bytes()
    meta = json.loads(companion)
    scale = float(lora_alpha)
    return {
        'metadata': meta,
        'metadata_sha256': hashlib.sha256(companion).hexdigest(),
        'adapter_sha256': sha256_file(path),
        'lora_alpha': scale,
        'effective_scale': (float(meta['alpha']) / int(meta['rank'])) * scale if scale else 0.0,
    }


def attach_lora_adapter(model, lora_adapter_path, lora_alpha, mx):
    """Apply WiSE-FT scaling and return the companion fields plus exact provenance."""
    adapter_path = Path(lora_adapter_path).resolve(strict=True)
    provenance = lora_adapter_provenance(adapter_path, lora_alpha)
    meta = provenance['metadata']
    result = dict(meta, provenance=provenance)
    if provenance['lora_alpha'] == 0.0:
        return result

    from mlx.utils import tree_unflatten
    from mlx_vlm.trainer import get_peft_model
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear

    model.freeze()
    layers = model.language_model.model.layers
    rank = int(meta['rank'])
    alpha = float(meta['alpha'])
    for idx in range(int(meta['layer_start']), len(layers)):
        layer = layers[idx]
        projs = (
            ['in_proj_qkv', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']
            if layer.is_linear
            else ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
        )
        layers[idx] = get_peft_model(layer, projs, rank=rank, alpha=alpha, dropout=0.0, verbose=False)

    include_proj = bool(meta.get('vision_projector'))
    if include_proj and hasattr(model, 'vision_tower') and hasattr(model.vision_tower, 'merger'):
        model.vision_tower.merger = get_peft_model(
            model.vision_tower.merger, ['linear_fc1', 'linear_fc2'], rank=rank, alpha=alpha, dropout=0.0, verbose=False,
        )

    include_vblocks = bool(meta.get('vision_blocks'))
    if include_vblocks and hasattr(model, 'vision_tower') and hasattr(model.vision_tower, 'blocks'):
        vblocks = model.vision_tower.blocks
        v_start = int(meta.get('vision_block_start', 0))
        for idx in range(v_start, len(vblocks)):
            vblocks[idx] = get_peft_model(
                vblocks[idx], ['qkv', 'proj', 'linear_fc1', 'linear_fc2'], rank=rank, alpha=alpha, dropout=0.0, verbose=False,
            )

    weights = mx.load(str(adapter_path))
    cast_weights = [(k, v.astype(mx.bfloat16) if v.dtype == mx.float32 else v) for k, v in weights.items()]
    scope = meta.get('weight_scope', 'language_model')
    target_mod = model if scope == 'model' else model.language_model
    target_mod.update(tree_unflatten(cast_weights))
    for _, mod in target_mod.named_modules():
        if isinstance(mod, LoRALinear):
            mod.scale = provenance['effective_scale']
    mx.eval(target_mod.parameters())
    return result
