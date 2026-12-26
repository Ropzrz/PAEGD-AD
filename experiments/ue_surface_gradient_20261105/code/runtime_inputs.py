"""Hash-bound RGB/UV anchors and actual Oodle mip decoding."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from freeze_inputs import PREVIOUS, R, STAGE, checked, load

sys.path.insert(0, str(R / 'code'))
from ue_codec_client import decode_bc1


def rgb(path, expected_size):
    with Image.open(path) as image:
        assert image.size == expected_size
        pixels = np.array(image.convert('RGB'), copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255


def save_texture(path, image):
    assert image.shape == (1, 3, 512, 512) and torch.isfinite(image).all()
    pixels = image.detach()[0].mul(255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    with path.open('xb') as file:
        Image.fromarray(pixels).save(file, format='PNG')


def mip_chain(entry, levels):
    checked(entry['png'], entry['png_sha256'])
    checked(entry['response'], entry['response_sha256'])
    metadata = load(entry['response'])['metadata']
    assert metadata['encoder'] == 'UE5 Oodle Texture' and metadata['pixel_format'] == 'PF_DXT1'
    assert metadata['srgb'] and metadata['oodle_effort'] == 20 and metadata['oodle_rdo'] == 0
    assert len(entry['mips']) == 10
    output = {}
    for level in set(levels):
        mip = entry['mips'][level]
        checked(mip['file'], mip['sha256'])
        assert mip['width'] == mip['height'] == 512 // 2**level
        output[level] = decode_bc1(Path(mip['file']).read_bytes(), mip['width'], mip['height'])
    return output


def initial_sources(frozen, uv):
    sources = {}
    for sid in frozen['optimization_ids']:
        old = frozen['reused_opt_I_anchors'].get(sid)
        if old is not None:
            path, digest, level = old['native_png'], old['native_png_sha256'], old['resident_level']
        else:
            receipt = load(STAGE / 'initial_I_1636_production/production_receipt.json')
            assert receipt['sample_id'] == sid and receipt['texture_sha256'] == frozen['initial_texture']['png_sha256']
            path, digest, level = receipt['png'], receipt['png_sha256'], receipt['resident_level']
        checked(path, digest)
        assert digest == uv['surfaces'][sid]['production_rgb_sha256']
        sources[sid] = {'png': path, 'png_sha256': digest, 'resident_level': level}
    return sources


def anchors(visible_uv, sources, entry, gain):
    coded = mip_chain(entry, {row['resident_level'] for row in sources.values()})
    rows = {}
    for sid, source in sources.items():
        cache = visible_uv['surfaces'][sid]
        checked(cache['path'], cache['sha256'])
        checked(source['png'], source['png_sha256'])
        if 'texture_sha256' in source:
            assert source['texture_sha256'] == entry['png_sha256']
        with np.load(cache['path'], allow_pickle=False) as data:
            indices = torch.from_numpy(data['indices'].astype(np.int64))
            uv = torch.from_numpy(data['uv'])
        assert len(indices) >= 1024 and uv.shape == (len(indices), 2)
        assert (indices >= 0).all() and (indices < 1920 * 1080).all() and torch.isfinite(uv).all()
        assert len(indices) == len(torch.unique(indices))
        level = source['resident_level']
        rows[sid] = {'rgb': rgb(source['png'], (1920, 1080)), 'indices': indices, 'uv': uv,
                     'resident_level': level, 'anchor_mip': coded[level], 'gain': gain}
    return rows


def historical_development(frozen):
    """Read audited BF/I rows only for the eight reclassified dev cameras."""
    previous = PREVIOUS / 'delivery_F01'
    manifest = load(previous / 'DELIVERY_SHA256.json')['files']
    for name in ('final_proxy_metrics.json', 'final_native_metrics.json'):
        checked(previous / name, manifest[name]['sha256'])
    proxy = load(previous / 'final_proxy_metrics.json')
    native = load(previous / 'final_native_metrics.json')
    rows = {}
    for sid in frozen['development_ids']:
        rows[sid] = {}
        for condition, key in (('BF', 'original_bf'), ('I', 'initial_texture')):
            records = [proxy[condition][sid]] + [native[f'{condition}_r{k}'][sid] for k in (1, 2)]
            for row in records:
                assert row['texture_sha256'] == frozen[key]['png_sha256'] and row['sample_id'] == sid
                checked(row['png'], row['png_sha256'])
            rows[sid][condition] = records
    return rows
