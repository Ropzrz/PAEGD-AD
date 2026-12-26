"""Create the one fixed signed UV-oriented color probe pair around I."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from freeze_inputs import STAGE, checked, load, sha


def main():
    frozen = load(STAGE / 'input_freeze.json')
    initial = frozen['initial_texture']
    checked(initial['png'], initial['png_sha256'])
    with Image.open(initial['png']) as image:
        base = np.array(image.convert('RGB'), dtype=np.float64)
    assert base.shape == (512, 512, 3)
    centers = (np.arange(512) + 0.5) / 512
    u, v = np.meshgrid(centers, centers)
    pattern = np.stack((np.sin(2 * np.pi * u), np.cos(2 * np.pi * v),
                        np.sin(2 * np.pi * (u + 2 * v))), axis=-1)
    directory = STAGE / 'color_probes'
    directory.mkdir(exist_ok=False)
    textures = {}
    for name, sign in (('minus', -1), ('plus', 1)):
        path = directory / f'I_{name}.png'
        values = np.clip(np.rint(base + sign * 8 * pattern), 0, 255).astype(np.uint8)
        Image.fromarray(values).save(path)
        textures[name] = {'png': str(path), 'sha256': sha(path),
                          'max_abs_delta_RGB8': int(np.abs(values - base).max())}
    view_ids = ['1541', '4857', '0088', '3904']
    assert set(view_ids) <= set(frozen['optimization_ids'])
    manifest = {'stage': 'fixed_UV_color_pair', 'I_sha256': initial['png_sha256'],
                'source_sha256': sha(__file__), 'views': view_ids, 'sign_order': ['minus', 'plus'],
                'textures': textures, 'RGB8_amplitude': 8, 'planned_production_outputs': 8,
                'new_UE_outputs': 0, 'formal_scores_read': 0}
    (directory / 'probe_freeze.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
