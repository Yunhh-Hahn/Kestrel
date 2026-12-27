"""Colab ORPO v3 bundle packager, PyTorch PEFT -> MLX LoRA converter, and notebook generator.

Usage:
  # Package a local-only event training bundle and generate a notebook with a synthetic cloud fixture:
  .venv/bin/python scripts/colab_orpo_v3_kit.py --package-zip --write-notebook

  # Standalone conversion of a local PEFT adapter dir -> MLX safetensors + json:
  .venv/bin/python scripts/colab_orpo_v3_kit.py --convert-peft path/to/peft_dir --out Results/distill-orpo-v3/lora-orpo-v3-colab.safetensors
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_orpo_v3 as orpo3
from colab_triage_08b_kit import (
    LORA_SETUP, ORPO_BUNDLE_FILE, TRAINING_HELPERS, _code_cell, _notebook_data, _notebook_export,
    _notebook_intro, _write_bundle, _write_notebook, convert_peft_key_to_mlx,
)
from stage2_sponsor_attribution import sha256_file

DEFAULT_PAIRS_PATH = orpo3.DEFAULT_OUT_DIR / orpo3.PAIRS_FILENAME
DEFAULT_ZIP_PATH = orpo3.DEFAULT_OUT_DIR / 'orpo-v3-colab-bundle.zip'
DEFAULT_NOTEBOOK_PATH = REPO_ROOT / 'notebooks/colab_orpo_v3_qwen35_4b.ipynb'
DEFAULT_MAC_MODEL_DIR = str(orpo3.DEFAULT_MODEL_PATH)


def convert_peft_adapter_to_mlx(
    peft_dir,
    out_safetensors,
    *,
    layer_start=0,
    vision_projector=True,
    vision_blocks=False,
    vision_block_start=0,
    rank=16,
    alpha=32.0,
    pairs_count=None,
    extra_meta=None,
):
    """Convert a PyTorch PEFT LoRA adapter directory into MLX safetensors + companion JSON."""
    out_path = Path(out_safetensors).absolute()
    meta_path = out_path.with_suffix('.json')
    orpo3.require_fresh(out_path, meta_path)
    pdir = Path(peft_dir).resolve()
    src = pdir / 'adapter_model.safetensors'
    if not src.exists():
        raise FileNotFoundError(f'Missing {src}')

    cfg_path = pdir / 'adapter_config.json'
    if cfg_path.exists():
        pcfg = json.loads(cfg_path.read_text())
        rank = int(pcfg.get('r', rank))
        alpha = float(pcfg.get('lora_alpha', alpha))

    mlx_tensors = {}
    with safe_open(str(src), framework='numpy') as f:
        for key in sorted(f.keys()):
            if '.lora_A' not in key and '.lora_B' not in key:
                continue
            arr = f.get_tensor(key).astype(np.float32)
            if arr.ndim != 2:
                raise ValueError(f'Expected 2D LoRA tensor for {key}, got {arr.shape}')
            # PyTorch PEFT: lora_A=(r, in), lora_B=(out, r) -> MLX LoRALinear: lora_a=(in, r), lora_b=(r, out)
            mlx_key = convert_peft_key_to_mlx(key)
            mlx_tensors[mlx_key] = np.ascontiguousarray(arr.T)

    if not mlx_tensors:
        raise ValueError(f'No LoRA tensors found in {src}')

    has_proj = any(k.startswith('vision_tower.merger.') for k in mlx_tensors)
    has_vblocks = any(k.startswith('vision_tower.blocks.') for k in mlx_tensors)
    llm_layers = sorted({
        int(m.group(1))
        for k in mlx_tensors
        for m in [re.match(r'^language_model\.model\.layers\.(\d+)\.', k)]
        if m
    })
    vblock_idxs = sorted({
        int(m.group(1))
        for k in mlx_tensors
        for m in [re.match(r'^vision_tower\.blocks\.(\d+)\.', k)]
        if m
    })
    meta = {
        'model_dir': DEFAULT_MAC_MODEL_DIR,
        'weight_scope': 'model',
        'layer_start': min(llm_layers) if llm_layers else int(layer_start),
        'vision_projector': bool(has_proj or vision_projector),
        'vision_blocks': bool(has_vblocks or vision_blocks),
        'vision_block_start': min(vblock_idxs) if vblock_idxs else int(vision_block_start),
        'rank': int(rank),
        'alpha': float(alpha),
        'method': 'orpo_v3_colab_peft',
        'pairs': int(pairs_count) if pairs_count is not None else None,
        'source_sha256': sha256_file(src),
        'tensor_count': len(mlx_tensors),
    }
    if extra_meta:
        meta.update(extra_meta)
    with orpo3.new_outputs(out_path, meta_path) as (adapter, receipt):
        save_file(mlx_tensors, str(adapter))
        orpo3.write_json(receipt, meta)
    return meta


def package_colab_bundle(pairs_path=DEFAULT_PAIRS_PATH, zip_path=DEFAULT_ZIP_PATH, jpeg_quality=92):
    """Pack verified training examples with production prompts for local use only."""
    zpath, = orpo3.require_fresh(zip_path)
    pairs = orpo3.read_training_rows(pairs_path)
    result, _ = _write_bundle(zpath, {ORPO_BUNDLE_FILE: pairs}, jpeg_quality, False)
    return dict(result, pairs=len(pairs))


def build_colab_notebook(out_path=DEFAULT_NOTEBOOK_PATH, bundle_name=DEFAULT_ZIP_PATH.name):
    cells = [
        *_notebook_intro('ORPO for Qwen/Qwen3.5-4B', '4.51.0'),
        _notebook_data(bundle_name, triage=False),
        _code_cell(
            '# 3. Training configuration — flip TRAIN_VISION_BLOCKS for Run A vs Run B\n'
            'MODEL_ID = "Qwen/Qwen3.5-4B"\n'
            'TRAIN_VISION_BLOCKS = False   # False = Run A (merger + 32 LLM layers); True = Run B (+ ViT blocks)\n'
            'LAYER_START = 0               # 0 = all 32 LLM layers; 24 = top-8 LLM layers\n'
            'RANK = 16\n'
            'ALPHA = 32.0\n'
            'EPOCHS = 2\n'
            'LR = 1.5e-5\n'
            'ORPO_LAMBDA = 0.15\n'
            'GRAD_ACCUM = 4\n'
            'SEED = 42\n\n'
            'RUN_TAG = f"r{RANK}_L{LAYER_START}_proj" + ("_vblocks" if TRAIN_VISION_BLOCKS else "")\n'
            'OUT_DIR = Path(f"out_{RUN_TAG}")\n'
            'OUT_DIR.mkdir(parents=True, exist_ok=False)\n'
            'print("Run tag:", RUN_TAG)'
        ),
        _code_cell(
            '# 4. Load Qwen/Qwen3.5-4B (BF16 on A100 >=36GB, 4-bit NF4 QLoRA on L4/T4) & attach LoRA\n'
            'import torch\n'
            'from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig\n'
            'from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training\n\n'
            'torch.manual_seed(SEED)\n'
            'vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n'
            'use_4bit = vram_gb < 36.0\n'
            'print(f"Detected GPU VRAM: {vram_gb:.1f} GB -> use_4bit={use_4bit}")\n\n'
            'processor = AutoProcessor.from_pretrained(MODEL_ID)\n'
            'tok = processor.tokenizer\n'
            'bnb_cfg = BitsAndBytesConfig(\n'
            '    load_in_4bit=True,\n'
            '    bnb_4bit_quant_type="nf4",\n'
            '    bnb_4bit_use_double_quant=True,\n'
            '    bnb_4bit_compute_dtype=torch.bfloat16,\n'
            ') if use_4bit else None\n\n'
            'dtype = torch.bfloat16\n'
            'model = AutoModelForImageTextToText.from_pretrained(\n'
            '    MODEL_ID,\n'
            '    quantization_config=bnb_cfg,\n'
            '    torch_dtype=dtype,\n'
            '    device_map="auto",\n'
            ')\n'
            'if use_4bit:\n'
            '    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)\n'
            'else:\n'
            '    model.gradient_checkpointing_enable()\n'
            'model.config.use_cache = False\n\n'
            + LORA_SETUP
            + 'model.print_trainable_parameters()'
        ),
        _code_cell(
            '# 5. Run ORPO v3 training (exact same prompts & completion-only ORPO loss as Mac trainer)\n'
            'import math\n'
            'from contextlib import nullcontext as forward_context\n'
            + TRAINING_HELPERS
            + 'pairs = read_dataset(DATA_FILES[0])\n\n'
            'total_opt_steps = max(1, (len(pairs) * EPOCHS + GRAD_ACCUM - 1) // GRAD_ACCUM)\n'
            'warmup_steps = max(1, int(total_opt_steps * 0.1))\n'
            'optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)\n'
            'def lr_lambda(step):\n'
            '    if step < warmup_steps:\n'
            '        return max(0.05, float(step + 1) / float(warmup_steps))\n'
            '    prog = min(1.0, float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps)))\n'
            '    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))\n'
            'scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)\n\n'
            'rng = random.Random(SEED)\n'
            'model.train()\n'
            'optimizer.zero_grad()\n'
            'opt_step = 0\n'
            't0 = time.monotonic()\n\n'
            'for ep in range(1, EPOCHS + 1):\n'
            '    order = list(pairs)\n'
            '    rng.shuffle(order)\n'
            '    ep_losses, ep_margins = [], []\n'
            '    for idx, rec in enumerate(order, 1):\n'
            '        imgs = [Image.open(DATA_DIR / rel).convert("RGB") for rel in rec["images"]]\n'
            '        try:\n'
            '            prompt_inputs = encode_prompt(rec, imgs)\n'
            '            loss, log_or = preference_loss(prompt_inputs, rec)\n'
            '            (loss / GRAD_ACCUM).backward()\n'
            '            ep_losses.append(float(loss.item()))\n'
            '            ep_margins.append(float(log_or.item()))\n\n'
            '            if idx % GRAD_ACCUM == 0 or idx == len(order):\n'
            '                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n'
            '                optimizer.step()\n'
            '                scheduler.step()\n'
            '                optimizer.zero_grad()\n'
            '                opt_step += 1\n'
            '            if idx == 1 or idx % 20 == 0 or idx == len(order):\n'
            '                print(json.dumps({"ep": ep, "step": idx, "total": len(order), "opt_step": opt_step, "mean_loss": round(sum(ep_losses[-20:])/len(ep_losses[-20:]), 4), "mean_log_or": round(sum(ep_margins[-20:])/len(ep_margins[-20:]), 4), "elapsed_s": round(time.monotonic()-t0, 1)}), flush=True)\n'
            '        finally:\n'
            '            for im in imgs:\n'
            '                im.close()\n\n'
            'peft_dir = OUT_DIR / "peft"\n'
            'save_checkpoint(model, peft_dir)\n'
            'print("Saved PEFT adapter to", peft_dir)'
        ),
        _notebook_export(),
    ]
    return _write_notebook(out_path, cells, 'A100')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-zip', action='store_true', help='Build local-only event ZIP')
    parser.add_argument('--write-notebook', action='store_true', help='Generate a local training notebook with synthetic cloud example')
    parser.add_argument('--convert-peft', type=Path, help='Convert a PyTorch PEFT adapter dir to MLX safetensors + json')
    parser.add_argument('--pairs', type=Path, default=DEFAULT_PAIRS_PATH)
    parser.add_argument('--zip-out', type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument('--notebook-out', type=Path, default=DEFAULT_NOTEBOOK_PATH)
    parser.add_argument('--out', type=Path, help='Output .safetensors path for --convert-peft')
    args = parser.parse_args()

    if not (args.package_zip or args.write_notebook or args.convert_peft):
        parser.error('Specify at least one of --package-zip, --write-notebook, or --convert-peft')

    if args.package_zip:
        print(json.dumps(package_colab_bundle(args.pairs, args.zip_out), indent=2))
    if args.write_notebook:
        print(json.dumps(build_colab_notebook(args.notebook_out, args.zip_out.name), indent=2))
    if args.convert_peft:
        if not args.out:
            parser.error('--convert-peft requires --out')
        print(json.dumps(convert_peft_adapter_to_mlx(args.convert_peft, args.out), indent=2))


if __name__ == '__main__':
    main()
