"""Synthetic duplicate-anchor canonicalization, plus actual stage-module origin checks."""
from stage_common import *
import datetime
import importlib
import torch
import numpy as np
from PIL import Image
from proxy_engine import ProxyEngine, save_png


def main():
    origins = {}
    for name in ['proxy_engine', 'transforms', 'calibration', 'native_capture', 'official_metrics',
                 'decisions', 'coverage_qa', 'result_summary']:
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve().is_relative_to(B / 'code'), (name, module.__file__)
        origins[name] = {'path': module.__file__, 'sha256': sha(module.__file__)}
    folder = B / 'evidence' / ('synthetic_canonical_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir()
    texture = folder / 'toy_texture.png'
    Image.new('RGB', (32, 32), (100, 100, 100)).save(texture)
    digest = sha(texture)
    legacy = torch.full((1, 3, 32, 32), 100 / 255)
    drifted = legacy.clone()
    drifted[0, 0, 0, 0] = 101 / 255
    first, second = folder / 'legacy_first.png', folder / 'legacy_second.png'
    save_png(legacy, first)
    save_png(drifted, second)
    entry = folder / 'toy_entry.json'
    save(entry, {'png_sha256': digest})
    anchors = []
    for index, file in enumerate([first, second]):
        actual = folder / ('toy_actual%d.png' % index)
        Image.new('RGB', (32, 32), (120 + index * 20,) * 3).save(actual)
        anchors.append({'anchor': 'toy%d' % index, 'texture_sha256': digest, 'codec_entry': str(entry),
                        'rows': {'toy': {'full_proxy': {'png': str(file), 'png_sha256': sha(file)},
                                         'native': [{'png': str(actual), 'png_sha256': sha(actual), 'repeat': 1}]}}})
    engine = ProxyEngine.__new__(ProxyEngine)
    engine.device = 'cpu'
    engine.ids = ('toy',)
    engine.levels = {'toy': 0}
    engine.masks = {'toy': torch.ones((1, 1, 32, 32))}
    engine.anchor_cache = {}
    calls = []
    engine.chain = lambda entry: {0: torch.zeros((1, 1, 1, 3))}
    engine.unchanged = lambda: None

    def synthetic_forward(sid, chain):
        calls.append(sid)
        return legacy if len(calls) <= 2 else drifted

    engine._scene_raw = synthetic_forward
    canonical = engine.prepare_anchor_cache(anchors, folder / 'canonical')
    a = canonical[0]['rows']['toy']['full_proxy']
    b = canonical[1]['rows']['toy']['full_proxy']
    assert a['png_sha256'] == b['png_sha256'] == sha(first) and len(engine.anchor_cache) == 1
    rows = load(folder / 'canonical/manifest.json')['reviews']
    assert rows[1]['duplicate_texture_reuses_first_same_key_canonical']
    assert all(check['exact_UE_input'] for row in rows for check in row['UE_inputs'])
    verify_sources()
    result = {'status': 'passed_synthetic_duplicate_anchor_and8_module_origin_checks',
              'source_sha256': sha(__file__), 'module_origins': origins,
              'toy_manifest_sha256': sha(folder / 'canonical/manifest.json'),
              'same_texture_view_keys': 1, 'synthetic_native_inputs_restored': 2,
              'new_UE_or_codec_or_detector_or_PRN_calls': 0, 'real_texture_updates': 0,
              'scope': 'Isolated numerical cache test with synthetic forward/codec stubs, not actual PRN/UE/codec validation; real geometry/96restorations remain pending preflight.'}
    save(B / 'evidence/numerical_contract_tests.json', result)
    print(result['status'])


if __name__ == '__main__':
    main()
