from contextlib import contextmanager
import importlib
from pathlib import Path

from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

HEIF_POLICY = 'heif-primary-container-orientation-rgb8-v1'
HEIF_PIN = '1.8.1'
_HEIF_BRANDS = {b'heic', b'heix', b'hevc', b'hevx', b'heim', b'heis', b'hevm', b'hevs', b'mif1', b'msf1'}


def is_heif(path):
    with Path(path).open('rb') as handle:
        header = handle.read(4096)
    if len(header) < 16 or header[4:8] != b'ftyp':
        return False
    size = int.from_bytes(header[:4], 'big')
    brands = {header[8:12], *(header[i:i + 4] for i in range(16, min(size, len(header)), 4))}
    return bool(brands & _HEIF_BRANDS) and not bool(brands & {b'avif', b'avis'})


def _heif_module():
    try:
        return importlib.import_module('pillow_heif')
    except ImportError as error:
        raise RuntimeError(
            f'HEIF decoding requires pillow-heif=={HEIF_PIN}. Install it in .venv with '
            f'uv pip install --python .venv/bin/python --no-deps pillow-heif=={HEIF_PIN}'
        ) from error


def decoder_identity(path):
    if not is_heif(path):
        return None
    decoder = _heif_module()
    runtime = decoder.libheif_info()
    return dict(policy=HEIF_POLICY, pillow=PILLOW_VERSION,
                pillow_heif=decoder.__version__, libheif=runtime['libheif'],
                decoders=runtime['decoders'])


def oriented_size(path):
    if is_heif(path):
        decoder = _heif_module()
        return decoder.open_heif(path).size
    with Image.open(path) as source:
        width, height = source.size
        orientation = source.getexif().get(274, 1)
    if orientation in (5, 6, 7, 8):
        return height, width
    return width, height


@contextmanager
def open_rgb(path):
    if is_heif(path):
        decoder = _heif_module()
        source = decoder.open_heif(path, convert_hdr_to_8bit=True).to_pillow()
    else:
        source = Image.open(path)
    try:
        oriented = ImageOps.exif_transpose(source)
        try:
            image = oriented.convert('RGB')
        finally:
            oriented.close()
        try:
            yield image
        finally:
            image.close()
    finally:
        source.close()
