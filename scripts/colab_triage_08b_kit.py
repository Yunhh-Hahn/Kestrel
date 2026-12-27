"""Phase 2 Google Colab distillation kit for Qwen3.5-0.8B (or Qwen3.5-2B) triage student.

Builds a strict zero-leakage 2025+2026 SFT + ORPO dataset (0 photos from 2024 holdout),
packages images for local training, and generates a notebook with a synthetic cloud fixture.
Keep all event data and trained event adapters on the local machine.

Usage:
  .venv/bin/python scripts/colab_triage_08b_kit.py --build-dataset --package-zip --write-notebook
"""
import argparse
import hashlib
import inspect
from io import BytesIO
import json
from pathlib import Path
import random
import re
import sys
import zipfile

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from image_decode import open_rgb
from stage2_sponsor_attribution import (
    build_stage1_packets,
    compact_context,
    make_resolver,
    read_json,
    sha256_file,
)
import train_orpo_v3 as orpo3

DEFAULT_OUT_DIR = REPO_ROOT / 'Results/distill-triage-08b'
DEFAULT_SFT_PATH = DEFAULT_OUT_DIR / 'sft-2025-2026.jsonl'
DEFAULT_PAIRS_SRC = orpo3.DEFAULT_OUT_DIR / orpo3.PAIRS_FILENAME
DEFAULT_PAIRS_PATH = DEFAULT_OUT_DIR / 'orpo-pairs-2025-2026.jsonl'
DEFAULT_ZIP_PATH = DEFAULT_OUT_DIR / 'triage-08b-colab-bundle.zip'
DEFAULT_NOTEBOOK_PATH = DEFAULT_OUT_DIR / 'colab_triage_qwen35_08b.ipynb'


def build_triage_datasets(
    sft_out=DEFAULT_SFT_PATH,
    pairs_out=DEFAULT_PAIRS_PATH,
    pairs_src=DEFAULT_PAIRS_SRC,
    seed=42,
    max_neg_ratio=2.0,
):
    """Build zero-leakage 2025+2026 SFT JSONL + ORPO contrast pairs JSONL."""
    sft_path, pairs_path = orpo3.require_fresh(sft_out, pairs_out)
    holdout_2024_ids = orpo3.holdout_ids()
    positives = []
    negatives = []

    for year in orpo3.TRAIN_YEARS:
        cfg = orpo3.DEFAULT_SOURCES[year]
        s1_dir = Path(cfg['stage1_dir'])
        ctx_path = Path(cfg['context_path'])
        labels_path = Path(cfg['labels_path'])
        cctx = compact_context(read_json(ctx_path))
        resolve = make_resolver(cctx)
        gt = orpo3.load_ground_truth_by_id(labels_path, cctx)
        built = build_stage1_packets(s1_dir, context_path=ctx_path)

        base, v2 = orpo3.source_predictions(cfg)
        for pkt in built['shortlist_packets']:
            pid = pkt['id']
            if pid in holdout_2024_ids:
                raise ValueError(f'2024 holdout leak detected: {pid}')
            decision = orpo3.sft_target(gt.get(pid), v2.get(pid, base.get(pid, {})), resolve)
            if decision is None:
                continue
            source, target = decision
            bucket = positives if source == 'gt_pos' else negatives
            bucket.append(dict(year=year, id=pid, file=pkt['file'], evidence_crop=pkt.get('evidence_crop'),
                               ocr_lines=pkt.get('ocr_lines') or [], compact_context=cctx,
                               source=source, target=target))

    # Use only inspected gt_neg & teacher_neg (exclude uninspected migrated negatives)
    rng = random.Random(seed)
    max_negs = max(len(positives), int(round(len(positives) * max_neg_ratio)))
    gt_negs = [n for n in negatives if n['source'] == 'gt_neg']
    t_negs = [n for n in negatives if n['source'] == 'teacher_neg']
    rng.shuffle(gt_negs)
    rng.shuffle(t_negs)
    chosen_negs = (gt_negs + t_negs)[:max_negs]

    sft_rows = positives + chosen_negs
    rng.shuffle(sft_rows)

    pairs = orpo3.read_training_rows(pairs_src, importing=True)
    sft_rows = orpo3.validated_rows(sft_rows, sft=True)
    with orpo3.new_outputs(sft_path, pairs_path) as (sft, preferences):
        orpo3.write_rows(sft, sft_rows)
        orpo3.write_rows(preferences, pairs)

    return {
        'sft_path': str(sft_path),
        'sft_total': len(sft_rows),
        'sft_positives': len(positives),
        'sft_negatives': len(chosen_negs),
        'sft_years': sorted({r['year'] for r in sft_rows}),
        'orpo_pairs_path': str(pairs_path),
        'orpo_pairs_total': len(pairs),
        'orpo_years': sorted({int(r['year']) for r in pairs}),
        'holdout_2024_leak_count': 0,
    }


def _pack_image_pair(zf, seen_files, rec, jpeg_quality=90):
    """Deduplicate and pack pre-resized overview + optional detail crop into zip."""
    crop = rec.get('evidence_crop')
    key = (rec['year'], rec['id'], tuple(crop) if crop is not None else None)
    if key in seen_files:
        return seen_files[key]

    stem = f"{rec['year']}_{rec['id']}"
    if crop is not None:
        crop_digest = hashlib.sha256(json.dumps(crop).encode()).hexdigest()
        stem += f'_c{crop_digest}'
    rel_imgs = []
    with open_rgb(rec['file']) as decoded:
        images = orpo3.resized_pair_images(decoded, crop)
    try:
        for suffix, image in zip(('ov', 'crop'), images):
            path = f'images/{stem}_{suffix}.jpg'
            with BytesIO() as buf:
                image.save(buf, format='JPEG', quality=jpeg_quality, optimize=True)
                zf.writestr(path, buf.getvalue())
            rel_imgs.append(path)
    finally:
        for image in images:
            image.close()
    orpo3.verify_original(rec)
    seen_files[key] = rel_imgs
    return rel_imgs


def _pack_rows(zf, filename, rows, seen, jpeg_quality, enum_escape):
    packed = []
    for rec in rows:
        images = _pack_image_pair(zf, seen, rec, jpeg_quality=jpeg_quality)
        example = {k: rec[k] for k in ('year', 'id', 'category', 'source', 'target', 'chosen', 'rejected') if k in rec}
        packed.append(dict(example, images=images, **orpo3.training_prompt(rec, enum_escape)))
    zf.writestr(filename, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in packed))


ORPO_BUNDLE_FILE = 'pairs-colab.jsonl'


def _write_bundle(zpath, datasets, jpeg_quality, enum_escape):
    seen = {}
    with orpo3.new_outputs(zpath) as (staged,), zipfile.ZipFile(
            staged, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for filename, rows in datasets.items():
            _pack_rows(zf, filename, rows, seen, jpeg_quality, enum_escape)
        zf.writestr('scope.txt', 'local-event')
    summary = {
        'zip_path': str(zpath),
        'images_packed': sum(map(len, seen.values())),
        'size_mb': round(zpath.stat().st_size / (1024 * 1024), 2),
        'sha256': sha256_file(zpath),
    }
    return summary, len(seen)


def package_colab_bundle(
    sft_path=DEFAULT_SFT_PATH,
    pairs_path=DEFAULT_PAIRS_PATH,
    zip_path=DEFAULT_ZIP_PATH,
    jpeg_quality=90,
    use_enum_escape_policy=True,
):
    """Create a local-only event archive with production-rendered prompt turns."""
    zpath, = orpo3.require_fresh(zip_path)
    sft_rows = orpo3.read_training_rows(sft_path, sft=True)
    pairs_rows = orpo3.read_training_rows(pairs_path)
    datasets = {DEFAULT_SFT_PATH.name: sft_rows, DEFAULT_PAIRS_PATH.name: pairs_rows}
    result, image_sets = _write_bundle(zpath, datasets, jpeg_quality, use_enum_escape_policy)
    return dict(result, sft_rows=len(sft_rows), orpo_pairs=len(pairs_rows), unique_image_sets=image_sets)


def _md_cell(text):
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [line + '\n' for line in text.strip('\n').splitlines()],
    }


def _code_cell(code):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [line + '\n' for line in code.strip('\n').splitlines()],
    }


def _basename(name):
    if (not isinstance(name, str) or not name.strip() or name in ('.', '..')
            or '/' in name or '\\' in name or not name.isprintable()):
        raise ValueError('Expected a single printable artifact basename')
    return name


def _notebook_data(bundle_name, *, triage, enum_escape=False):
    # No event content is included in the notebook or used by its cloud example.
    fixture = dict(compact_context={'event': 'Synthetic fixture', 'sponsors': ['Example']},
                   ocr_lines=[], evidence_crop=None)
    prompt = orpo3.training_prompt(fixture, enum_escape)
    filenames = [DEFAULT_SFT_PATH.name, DEFAULT_PAIRS_PATH.name] if triage else [ORPO_BUNDLE_FILE]
    return _code_cell(
        f'BUNDLE_NAME = {json.dumps(_basename(bundle_name))}\n'
        f'FIXTURE_PROMPT = {json.dumps(prompt)}\n'
        f'DATA_FILES = {json.dumps(filenames)}\n'
        """import os, sys, json, tempfile, zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from PIL import Image

def save_checkpoint(model, destination):
    require_fresh(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "peft"
        model.save_pretrained(staged)
        staged.rename(destination)

cloud = "google.colab" in sys.modules or any(k.startswith(("COLAB_", "KAGGLE_")) for k in os.environ)
local_dir = os.environ.get("KESTREL_LOCAL_BUNDLE_DIR")
if cloud and local_dir:
    raise RuntimeError("Event training requires a local machine")
work = tempfile.TemporaryDirectory()
DATA_DIR = Path(work.name)
if local_dir:
    with zipfile.ZipFile(Path(local_dir) / BUNDLE_NAME) as zf:
        if zf.read("scope.txt") != b"local-event":
            raise ValueError("Expected a verified local training bundle")
        zf.extractall(DATA_DIR)
else:
    Image.new("RGB", (256, 256), "white").save(DATA_DIR / "fixture.png")
    negative = dict(evidence="Blank image", route="none", primary_sponsors=[], secondary_sponsors=[], confidence="high")
    wrong = dict(negative, route="sponsor", primary_sponsors=["Example"])
    row = dict(FIXTURE_PROMPT, images=["fixture.png"], target=negative, chosen=negative, rejected=wrong)
    for name in DATA_FILES:
        (DATA_DIR / name).write_text(json.dumps(row) + "\\n")
""" + inspect.getsource(orpo3.require_fresh) + '\n' + inspect.getsource(orpo3.new_outputs))


def convert_peft_key_to_mlx(peft_key):
    """Map HuggingFace PEFT Qwen3.5 LoRA tensor key -> MLX LoRALinear key (weight_scope='model')."""
    k = str(peft_key)
    if k.startswith('base_model.model.'):
        k = k[len('base_model.model.'):]
    if k.startswith('model.'):
        k = k[len('model.'):]

    # Map top-level module prefixes to mlx_vlm qwen3_5 names
    if k.startswith('language_model.layers.'):
        k = 'language_model.model.' + k[len('language_model.'):]
    elif k.startswith('layers.'):
        k = 'language_model.model.' + k
    elif k.startswith('visual.'):
        k = 'vision_tower.' + k[len('visual.'):]

    # Map PEFT lora_A / lora_B suffixes to MLX lora_a / lora_b
    k = re.sub(r'\.lora_A(?:\.[^.]+)?\.weight$', '.lora_a', k)
    k = re.sub(r'\.lora_B(?:\.[^.]+)?\.weight$', '.lora_b', k)
    return k


def _notebook_intro(title, transformers_version):
    return [
        _md_cell(
            f'# Kestrel {title}\n\n'
            'Cloud runs use a synthetic non-event fixture only. Keep event photos, OCR, context and adapters local. '
            'For event training, start Jupyter on your local GPU machine with KESTREL_LOCAL_BUNDLE_DIR '
            'set to the directory containing the freshly packaged ZIP. Leave it unset for the synthetic example.'
        ),
        _code_cell(
            '# 1. Check GPU & install dependencies\n'
            '!nvidia-smi\n'
            f'!pip -q install -U "transformers>={transformers_version}" peft accelerate bitsandbytes safetensors qwen-vl-utils pillow'
        ),
    ]


LORA_SETUP = r"""import re

llm_leaf_names = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "gate_proj", "up_proj", "down_proj"}
vproj_leaf_names = {"linear_fc1", "linear_fc2"}
vblock_leaf_names = {"qkv", "proj", "linear_fc1", "linear_fc2"}
target_modules = []
for name, mod in model.named_modules():
    if not isinstance(mod, torch.nn.Linear) and "Linear4bit" not in type(mod).__name__:
        continue
    leaf = name.rsplit(".", 1)[-1]
    m_llm = re.search(r"layers\.(\d+)\.", name)
    if m_llm and "visual" not in name and int(m_llm.group(1)) >= LAYER_START and leaf in llm_leaf_names:
        target_modules.append(name)
    elif ".merger." in name and "deepstack" not in name and leaf in vproj_leaf_names:
        target_modules.append(name)
    elif TRAIN_VISION_BLOCKS and ".blocks." in name and "visual" in name and leaf in vblock_leaf_names:
        target_modules.append(name)

print(f"Matched {len(target_modules)} LoRA target modules")
model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none", target_modules=target_modules))
"""


TRAINING_HELPERS = """import random, time
import torch.nn.functional as F

def encode_prompt(rec, imgs):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": rec["system_prompt"]}]},
        {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": rec["user_prompt"]}]},
    ]
    try:
        pt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        pt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[pt], images=imgs, return_tensors="pt")

def read_dataset(name):
    return [json.loads(line) for line in (DATA_DIR / name).read_text().splitlines() if line.strip()]

def completion_ids(target):
    eos = [tok.eos_token_id] if isinstance(tok.eos_token_id, int) else []
    text = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    return tok.encode(text, add_special_tokens=False) + eos

def seq_mean_logprob(prompt_inputs, comp_ids):
    device = model.device
    p_ids = prompt_inputs["input_ids"].to(device)
    c_arr = torch.tensor([comp_ids], dtype=p_ids.dtype, device=device)
    full_ids = torch.cat([p_ids, c_arr], dim=1)
    attn_mask = torch.ones_like(full_ids)
    p_len = p_ids.shape[1]
    c_len = len(comp_ids)
    kwargs = {"input_ids": full_ids, "attention_mask": attn_mask}
    if prompt_inputs.get("pixel_values") is not None:
        kwargs["pixel_values"] = prompt_inputs["pixel_values"].to(device, dtype=dtype)
    if prompt_inputs.get("image_grid_thw") is not None:
        kwargs["image_grid_thw"] = prompt_inputs["image_grid_thw"].to(device)
    if prompt_inputs.get("mm_token_type_ids") is not None:
        mm = prompt_inputs["mm_token_type_ids"].to(device)
        kwargs["mm_token_type_ids"] = torch.cat([mm, mm.new_zeros((mm.shape[0], c_len))], dim=1)
    with forward_context():
        out = model(**kwargs)
    logits = out.logits[:, p_len - 1 : p_len + c_len - 1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, c_arr.unsqueeze(-1)).squeeze(-1)
    return tok_lp.mean()

def preference_loss(prompt_inputs, rec):
    lp_w = seq_mean_logprob(prompt_inputs, completion_ids(rec["chosen"]))
    lp_l = seq_mean_logprob(prompt_inputs, completion_ids(rec["rejected"]))
    wc, lc = torch.clamp(lp_w, max=-1e-6), torch.clamp(lp_l, max=-1e-6)
    log_or = (wc - torch.log(-torch.expm1(wc))) - (lc - torch.log(-torch.expm1(lc)))
    return -lp_w + ORPO_LAMBDA * (-F.logsigmoid(log_or)), log_or

"""


def _notebook_export(*, artifact_name=None):
    if artifact_name is None:
        name = 'f"lora-orpo-v3-colab-{RUN_TAG}"'
        model_id = '"mlx-community/Qwen3.5-4B-MLX-4bit"'
        method = '"orpo_v3_colab_peft"'
        counts = '"pairs": len(pairs),'
        rows = 'pairs'
    else:
        name = json.dumps(artifact_name)
        model_id = 'MLX_MODEL_ID'
        method = 'f"triage_{TAG}_sft_orpo_colab"'
        counts = '"sft_rows": len(sft_rows), "orpo_pairs": len(orpo_pairs),'
        rows = 'sft_rows + orpo_pairs'
    return _code_cell(f"""# 6. Convert PEFT to MLX safetensors and JSON
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

{inspect.getsource(convert_peft_key_to_mlx)}
mlx_tensors = {{}}
with safe_open(str(peft_dir / "adapter_model.safetensors"), framework="numpy") as f:
    for key in sorted(f.keys()):
        if ".lora_A" not in key and ".lora_B" not in key:
            continue
        mlx_tensors[convert_peft_key_to_mlx(key)] = np.ascontiguousarray(f.get_tensor(key).astype(np.float32).T)

mlx_name = {name}
mlx_st = OUT_DIR / f"{{mlx_name}}.safetensors"
mlx_js = OUT_DIR / f"{{mlx_name}}.json"
meta = {{
    "model_dir": {model_id},
    "weight_scope": "model",
    "layer_start": int(LAYER_START),
    "vision_projector": any(k.startswith("vision_tower.merger.") for k in mlx_tensors),
    "vision_blocks": any(k.startswith("vision_tower.blocks.") for k in mlx_tensors),
    "vision_block_start": 0,
    "rank": int(RANK),
    "alpha": float(ALPHA),
    "method": {method},
    {counts}
    "tensor_count": len(mlx_tensors),
    "train_years": sorted({{r["year"] for r in {rows}}}) if local_dir else [],
    "holdout_years": [2024] if local_dir else [],
    "data_scope": "local-event" if local_dir else "synthetic-fixture",
}}
bundle = OUT_DIR / f"{{mlx_name}}.zip"
with new_outputs(mlx_st, mlx_js, bundle) as (weights, receipt, archive):
    save_file(mlx_tensors, str(weights))
    receipt.write_text(json.dumps(meta, indent=2) + "\\n")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(weights, mlx_st.name)
        zf.write(receipt, mlx_js.name)
print("Saved", bundle)
work.cleanup()
""")


def _write_notebook(out_path, cells, gpu_type):
    nb = {
        'nbformat': 4,
        'nbformat_minor': 5,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
            'accelerator': 'GPU',
            'colab': {'provenance': [], 'gpuType': gpu_type},
        },
        'cells': cells,
    }
    p = Path(out_path).absolute()
    with orpo3.new_outputs(p) as (staged,):
        orpo3.write_json(staged, nb)
    return {'notebook_path': str(p), 'cells': len(cells)}


def build_colab_notebook(
    out_path=DEFAULT_NOTEBOOK_PATH,
    base_model='Qwen/Qwen3.5-2B',
    sft_epochs=1,
    orpo_epochs=1,
    bundle_name=DEFAULT_ZIP_PATH.name,
    artifact_name='lora-triage-2b-v2-colab',
    use_enum_escape_policy=True,
):
    if base_model not in ('Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-2B'):
        raise ValueError('Unsupported triage base model')
    _basename(artifact_name)
    if any(type(v) is not int or v < 0 for v in (sft_epochs, orpo_epochs)):
        raise ValueError('Epoch counts must be non-negative integers')
    cells = [
        *_notebook_intro(f'SFT and ORPO for {base_model}', '5.0.0'),
        _notebook_data(bundle_name, triage=True, enum_escape=use_enum_escape_policy),
        _code_cell(
            '# 3. Config\n'
            f'BASE_MODEL = {json.dumps(base_model)}\n'
            'MLX_MODEL_ID = "mlx-community/Qwen3.5-0.8B-4bit" if "0.8B" in BASE_MODEL else "mlx-community/Qwen3.5-2B-4bit"\n'
            'TRAIN_VISION_BLOCKS = False\n'
            'LAYER_START = 0\n'
            'RANK = 16\n'
            'ALPHA = 32.0\n'
            f'SFT_EPOCHS = {int(sft_epochs)}\n'
            'SFT_LR = 2e-4\n'
            f'ORPO_EPOCHS = {int(orpo_epochs)}\n'
            'ORPO_LR = 3e-5\n'
            'ORPO_LAMBDA = 0.15\n'
            'GRAD_ACCUM = 4\n'
            'SEED = 42\n\n'
            'TAG = "08b" if "0.8B" in BASE_MODEL else "2b"\n'
            f'OUT_DIR = Path({json.dumps("out_" + artifact_name)})\n'
            'OUT_DIR.mkdir(parents=True, exist_ok=False)\n'
            'print("Training:", BASE_MODEL, "-> MLX target:", MLX_MODEL_ID)'
        ),
        _code_cell(
            '# 4. Load model & attach LoRA (BF16 on >=14GB for 0.8B/2B, or 4-bit NF4 automatically if tight)\n'
            'import torch\n'
            'from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig\n'
            'from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training\n\n'
            'torch.manual_seed(SEED)\n'
            'vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n'
            'use_4bit = vram_gb < 18.0 and "2B" in BASE_MODEL\n'
            'print(f"GPU VRAM: {vram_gb:.1f} GB -> use_4bit={use_4bit}")\n\n'
            'processor = AutoProcessor.from_pretrained(BASE_MODEL)\n'
            'tok = processor.tokenizer\n'
            'bnb_cfg = BitsAndBytesConfig(\n'
            '    load_in_4bit=True, bnb_4bit_quant_type="nf4",\n'
            '    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,\n'
            ') if use_4bit else None\n\n'
            'dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\n'
            'model = AutoModelForImageTextToText.from_pretrained(\n'
            '    BASE_MODEL, quantization_config=bnb_cfg, torch_dtype=dtype, device_map="auto",\n'
            ')\n'
            'if use_4bit:\n'
            '    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)\n'
            'else:\n'
            '    model.gradient_checkpointing_enable()\n'
            'model.config.use_cache = False\n\n'
            + LORA_SETUP
            + '# Keep trainable LoRA weights in float32 for FP16/BF16 numerical stability (GradScaler enabled on T4)\n'
            'for p in model.parameters():\n'
            '    if p.requires_grad:\n'
            '        p.data = p.data.float()\n'
            'model.print_trainable_parameters()'
        ),
        _code_cell(
            '# 5. Stage A (SFT) -> Stage B (ORPO) with exact Kestrel prompts\n'
            'def forward_context():\n'
            '    return torch.amp.autocast("cuda", dtype=dtype)\n\n'
            + TRAINING_HELPERS
            + 'sft_rows, orpo_pairs = [read_dataset(name) for name in DATA_FILES]\n'
            'print(f"Loaded SFT={len(sft_rows)} ORPO_pairs={len(orpo_pairs)}")\n\n'
            'scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))\n'
            'rng = random.Random(SEED)\n'
            'model.train()\n'
            't0 = time.monotonic()\n\n'
            '# Stage A: SFT\n'
            'opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SFT_LR, weight_decay=0.01)\n'
            'sft_steps = max(1, (len(sft_rows) * SFT_EPOCHS + GRAD_ACCUM - 1) // GRAD_ACCUM)\n'
            'sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sft_steps, eta_min=SFT_LR * 0.1)\n'
            'opt.zero_grad()\n'
            'for ep in range(1, SFT_EPOCHS + 1):\n'
            '    order = list(sft_rows)\n'
            '    rng.shuffle(order)\n'
            '    losses = []\n'
            '    for i, rec in enumerate(order, 1):\n'
            '        imgs = [Image.open(DATA_DIR / rel).convert("RGB") for rel in rec["images"]]\n'
            '        try:\n'
            '            pi = encode_prompt(rec, imgs)\n'
            '            loss = -seq_mean_logprob(pi, completion_ids(rec["target"]))\n'
            '            scaler.scale(loss / GRAD_ACCUM).backward()\n'
            '            losses.append(float(loss.item()))\n'
            '            if i % GRAD_ACCUM == 0 or i == len(order):\n'
            '                scaler.unscale_(opt)\n'
            '                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n'
            '                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()\n'
            '            if i == 1 or i % 50 == 0 or i == len(order):\n'
            '                print(json.dumps({"stage": "sft", "ep": ep, "step": i, "total": len(order), "loss": round(sum(losses[-50:])/len(losses[-50:]), 4), "elapsed_s": round(time.monotonic()-t0, 1)}), flush=True)\n'
            '        finally:\n'
            '            for im in imgs: im.close()\n\n'
            'sft_peft_dir = OUT_DIR / "peft_sft"\n'
            'save_checkpoint(model, sft_peft_dir)\n'
            'print("Saved intermediate SFT PEFT checkpoint to", sft_peft_dir)\n\n'
            '# Stage B: ORPO contrast sharpening\n'
            'opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=ORPO_LR, weight_decay=0.01)\n'
            'orpo_steps = max(1, (len(orpo_pairs) * ORPO_EPOCHS + GRAD_ACCUM - 1) // GRAD_ACCUM)\n'
            'sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=orpo_steps, eta_min=ORPO_LR * 0.1)\n'
            'opt.zero_grad()\n'
            'for ep in range(1, ORPO_EPOCHS + 1):\n'
            '    order = list(orpo_pairs)\n'
            '    rng.shuffle(order)\n'
            '    losses, margins = [], []\n'
            '    for i, rec in enumerate(order, 1):\n'
            '        imgs = [Image.open(DATA_DIR / rel).convert("RGB") for rel in rec["images"]]\n'
            '        try:\n'
            '            pi = encode_prompt(rec, imgs)\n'
            '            loss, log_or = preference_loss(pi, rec)\n'
            '            scaler.scale(loss / GRAD_ACCUM).backward()\n'
            '            losses.append(float(loss.item()))\n'
            '            margins.append(float(log_or.item()))\n'
            '            if i % GRAD_ACCUM == 0 or i == len(order):\n'
            '                scaler.unscale_(opt)\n'
            '                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n'
            '                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()\n'
            '            if i == 1 or i % 40 == 0 or i == len(order):\n'
            '                print(json.dumps({"stage": "orpo", "ep": ep, "step": i, "total": len(order), "loss": round(sum(losses[-40:])/len(losses[-40:]), 4), "log_or": round(sum(margins[-40:])/len(margins[-40:]), 4), "elapsed_s": round(time.monotonic()-t0, 1)}), flush=True)\n'
            '        finally:\n'
            '            for im in imgs: im.close()\n\n'
            'peft_dir = OUT_DIR / "peft"\n'
            'save_checkpoint(model, peft_dir)\n'
            'print("Saved PEFT adapter to", peft_dir)'
        ),
        _notebook_export(artifact_name=artifact_name),
    ]
    return _write_notebook(out_path, cells, 'T4')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dataset', action='store_true')
    parser.add_argument('--package-zip', action='store_true')
    parser.add_argument('--write-notebook', action='store_true')
    parser.add_argument('--sft-out', type=Path, default=DEFAULT_SFT_PATH)
    parser.add_argument('--pairs-src', type=Path, default=DEFAULT_PAIRS_SRC)
    parser.add_argument('--pairs-out', type=Path, default=DEFAULT_PAIRS_PATH)
    parser.add_argument('--zip-out', type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument('--notebook-out', type=Path, default=DEFAULT_NOTEBOOK_PATH)
    parser.add_argument('--use-enum-escape-policy', action='store_true', default=True)
    parser.add_argument('--no-enum-escape-policy', action='store_false', dest='use_enum_escape_policy')
    parser.add_argument('--base-model', type=str, default='Qwen/Qwen3.5-2B')
    parser.add_argument('--sft-epochs', type=int, default=1)
    parser.add_argument('--orpo-epochs', type=int, default=1)
    parser.add_argument('--artifact-name', type=str, default='lora-triage-2b-v2-colab')
    args = parser.parse_args()

    if not (args.build_dataset or args.package_zip or args.write_notebook):
        parser.error('Specify at least one of --build-dataset, --package-zip, or --write-notebook')

    if args.build_dataset:
        print(json.dumps(build_triage_datasets(args.sft_out, args.pairs_out, args.pairs_src), indent=2))
    if args.package_zip:
        print(json.dumps(package_colab_bundle(args.sft_out, args.pairs_out, args.zip_out, use_enum_escape_policy=args.use_enum_escape_policy), indent=2))
    if args.write_notebook:
        print(json.dumps(build_colab_notebook(args.notebook_out, base_model=args.base_model, sft_epochs=args.sft_epochs, orpo_epochs=args.orpo_epochs, bundle_name=args.zip_out.name, artifact_name=args.artifact_name, use_enum_escape_policy=args.use_enum_escape_policy), indent=2))


if __name__ == '__main__':
    main()
