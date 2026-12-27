"""Default batch-one SigLIP2 vision tower. Export once from the pinned local weights."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from reference_retrieval import Encoder, MODEL, PREPROCESS, REVISION, digest


CONTRACT = {'format': 'kestrel-siglip2-coreml/v1', 'model': MODEL, 'revision': REVISION,
            'preprocess': PREPROCESS, 'batch': 1, 'precision': 'fp16'}


class CoreMLUnavailable(RuntimeError):
    """Only backend failures allow the caller to retry the entire retrieval on MPS."""


def manifest_path(package):
    return package.with_suffix('.mlpackage.json')


def package_hashes(package):
    return {p.relative_to(package).as_posix(): digest(p)
            for p in sorted(package.rglob('*')) if p.is_file()}


def bind_package(package):
    """Bind the full package and external manifest to the same run as the other inputs."""
    package = Path(package).resolve(strict=True)
    manifest = manifest_path(package)
    data = json.loads(manifest.read_text())
    if data.get('contract') != CONTRACT:
        raise ValueError('Core ML export differs from the pinned SigLIP2 contract')
    files = package_hashes(package)
    if 'Manifest.json' not in files or files != data.get('sha256'):
        raise ValueError('Core ML package contents differ from the export manifest')
    return {str(manifest): digest(manifest), **{str(package / p): h for p, h in files.items()}}


class CoreMLEncoder(Encoder):
    """Use the same uint8 RGB preparation as Encoder for targets and all galleries."""

    def __init__(self, package, manifest_sha256):
        try:
            import coremltools as ct
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError) as error:
            raise CoreMLUnavailable(f'Core ML load failed: {error}') from error
        try:
            self.model = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
        except Exception as error:  # Core ML Tools 9 also throws plain Exception.
            raise CoreMLUnavailable(f'Core ML load failed: {error}') from error
        self.cache_signature = dict(CONTRACT, backend='coreml', unit='CPU_AND_NE',
                                    coremltools=ct.__version__, macos=platform.mac_ver()[0],
                                    numpy=np.__version__, pillow=version('Pillow'),
                                    manifest_sha256=manifest_sha256)
        self.batch_size = 64  # CPU preparation only. The ML Program predicts one crop at a time.
        self.lut = np.arange(256, dtype=np.float16) * np.float16(2 / 255) - np.float16(1)

    def encode_prepared(self, batches):
        features = []
        for batch in batches:
            for rgb in batch['_fast_uint8_nhwc']:
                pixels = np.ascontiguousarray(self.lut[rgb.transpose(2, 0, 1)[None]])
                try:
                    prediction = self.model.predict({'pixels': pixels})
                except Exception as error:
                    raise CoreMLUnavailable(f'Core ML prediction failed: {error}') from error
                try:
                    row = np.asarray(prediction['features'], dtype=np.float32)
                except (RuntimeError, OSError, ValueError, TypeError, KeyError) as error:
                    raise CoreMLUnavailable(f'Core ML prediction failed: {error}') from error
                if row.shape != (1, 768):
                    raise CoreMLUnavailable('Unexpected SigLIP2 feature shape')
                features.append(row)
        vectors = np.concatenate(features)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-4):
            raise CoreMLUnavailable('Invalid SigLIP2 output')
        return vectors / norms


def export(package):
    """Convert only the vision tower. Event data is never needed for conversion."""
    if package.suffix != '.mlpackage' or package.exists() or manifest_path(package).exists():
        raise ValueError('Specify a new .mlpackage path')
    import torch
    import coremltools as ct
    from transformers import AutoModel

    class Tower(torch.nn.Module):
        def __init__(self, vision):
            super().__init__()
            self.vision = vision

        def forward(self, pixels):
            return self.vision(pixel_values=pixels, return_dict=False)[1]

    torch.manual_seed(0)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                      dtype=torch.float32, attn_implementation='eager')
    tower = Tower(model.vision_model).eval()
    del model
    example = torch.rand(1, 3, 224, 224) * 2 - 1
    with torch.no_grad():
        traced = torch.jit.trace(tower, example, strict=False, check_trace=False)
        torch.testing.assert_close(traced(example), tower(example), rtol=1e-4, atol=1e-4)
    from contextlib import nullcontext
    workaround = nullcontext()
    if ct.__version__ == '9.0' and np.lib.NumpyVersion(np.__version__) >= '2.4.0':
        # Core ML Tools 9 casts single-element arrays directly to int, removed in NumPy 2.4.
        # Scope the workaround to this offline conversion, never to inference.
        from unittest.mock import patch
        from coremltools.converters.mil.frontend.torch import ops
        original_cast = ops._cast

        def cast_scalar(context, node, dtype, dtype_name):
            src = ops._get_inputs(context, node, expected=1)[0]
            if src.can_be_folded_to_const() and isinstance(src.val, np.ndarray) and src.val.size == 1:
                context.add(ops.mb.const(val=dtype(src.val.item()), name=node.name), node.name)
                return
            return original_cast(context, node, dtype, dtype_name)
        workaround = patch.object(ops, '_cast', cast_scalar)
    with workaround:
        converted = ct.convert(
            traced, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
            inputs=[ct.TensorType(name='pixels', shape=tuple(example.shape), dtype=np.float16)],
            outputs=[ct.TensorType(name='features', dtype=np.float16)],
            compute_precision=ct.precision.FLOAT16, skip_model_load=True,
        )
    package.parent.mkdir(parents=True, exist_ok=True)
    converted.save(str(package))
    metadata = dict(contract=CONTRACT, coremltools=ct.__version__, torch=torch.__version__,
                    sha256=package_hashes(package))
    with manifest_path(package).open('x') as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    export(parser.parse_args().output)
