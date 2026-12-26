"""Frozen role separation and shared unchanged project interfaces."""
from pathlib import Path
import sys
import math
R = Path('/data/zhurunze/TACO_Reproduction')
B = R / 'experiments/ue_generalization_20261101'
PARENT = R / 'experiments/ue_calibrated_20261031'
FULL = R / 'experiments/full_budget_20261031'
sys.path.insert(0, str(FULL / 'code'))
import common as parent
from common import sha, load, save, admit_gpu, PRN, PRN_SHA, GRAY, SOURCE_PLAN, BASE, PY, OLD, PRE
SPLIT = load(B / 'split_freeze.json')
TRAIN = tuple(SPLIT['training'])
VALID = tuple(SPLIT['validation'])
FINAL = tuple(SPLIT['test'])
OPT = TRAIN
ALL = TRAIN + VALID + FINAL
CFG = load(B / 'config.json')


def verify_sources():
    for filename in ['protocol_freeze.json', 'optimization_source_freeze.json']:
        p = B / filename
        if p.exists():
            for source, digest in load(p)['bindings'].items():
                assert sha(source) == digest, (filename, source)
    assert sha(PRN) == PRN_SHA
    assert sha(B / 'frozen/initial.png') == CFG['initial_png_sha256']


def test_access_ready(visibility=True):
    chosen = load(B / 'selected_png_freeze.json')
    assert chosen['optimization_steps_completed'] == 2560
    assert sha(chosen['png']) == chosen['png_sha256']
    if visibility:
        gate = load(B / 'test_correspondence_gate.json')
        assert gate['status'] == 'passed_all16_actual_correspondence_review' and gate['sample_ids'] == list(FINAL)


def samples(ids, final_gray=None):
    from dataset import TACODataset
    ids = tuple(ids)
    assert len(set(ids)) == len(ids) and set(ids) <= set(ALL)
    if set(ids) & set(FINAL):
        assert set(ids) <= set(FINAL) and final_gray
        test_access_ready()
    g = load(GRAY)
    assert sha(GRAY) == SPLIT['gray_manifest_sha256']
    assert g['role_counts'] == {'train': 249, 'validation': 61, 'monitored': 3}
    grays = {x['sample_id']: x for x in g['samples']}
    reader = TACODataset.__new__(TACODataset)
    reader.movie_dir = R / 'MovieRenders'
    reader.dtd_raw_dir = R / 'images'
    reader.texture_size = 512
    reader.ue_units_per_obj_unit = 100.
    reader.samples = []
    bindings = {str(GRAY): sha(GRAY), str(SOURCE_PLAN): sha(SOURCE_PLAN)}
    for sid in ids:
        row = SPLIT['rows'][sid]
        meta = Path(row['metadata'])
        assert sha(meta) == row['metadata_sha256'] and sha(row['mask']) == row['mask_sha256']
        files = {key: reader._resolve_pass_file(meta.parent, value, sid) for key, value in [('x_ref', 'rgb'), ('x_gray', 'Gray'), ('mask', 'Mask'), ('x_d', 'Depth')]}
        info = load(meta)
        reader.samples.append({'sample_id': sid, 'json_path': meta, 'info': info, 'files': files, 'texture_path': reader._resolve_texture(str(info['texture_id']))})
    output = {}
    for i, sid in enumerate(ids):
        sample = reader[i]
        spec = reader.samples[i]
        if sid in FINAL:
            item = final_gray[sid]
            gray = Path(item['png'])
            assert sha(gray) == item['sha256']
        else:
            item = grays[sid]
            gray = GRAY.parent / item['png']
            assert sha(gray) == item['png_sha256']
            assert sha(spec['json_path']) == item['source_metadata_sha256']
            assert sha(spec['files']['x_ref']) == item['reference_sha256']
        sample['x_gray'] = reader._read_rgb(gray)
        assert sample['x_gray'].shape == sample['x_ref'].shape == (3, 1080, 1920)
        output[sid] = sample
        for p in [spec['json_path'], gray, *spec['files'].values(), spec['texture_path']]:
            bindings[str(p)] = sha(p)
    return output, bindings


def lr(step):
    assert 1 <= step <= 2560
    return .0003 + (.003 - .0003) * .5 * (1 + math.cos(math.pi * (step - 1) / 2559))
