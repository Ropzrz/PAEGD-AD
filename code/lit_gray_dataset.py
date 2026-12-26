"""Opt-in, provenance-checked lit-gray inputs; original captures stay unchanged."""
import hashlib
import json
from pathlib import Path

from PIL import Image
from dataset import TACODataset


GRAY_POLICY = 'ue_lit_srgb127_surface_slots_0_3_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_gray_manifest(manifest_path, source_plan_path, samples):
    manifest_path, source_plan_path = Path(manifest_path).resolve(), Path(source_plan_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    plan = json.loads(source_plan_path.read_text(encoding='utf8'))
    if (manifest.get('schema_version') != 1 or manifest.get('status') != 'completed'
            or manifest.get('gray_input_policy') != GRAY_POLICY):
        raise ValueError('A completed, supported lit-gray collection is required')
    if manifest['source_adaptation_plan_sha256'] != sha(source_plan_path):
        raise ValueError('Gray collection belongs to another frozen subset')
    expected = {sid: role for role, ids in plan['sample_ids'].items() for sid in ids}
    if sum(map(len,plan['sample_ids'].values())) != len(expected):
        raise ValueError('Frozen source roles overlap')
    actual = {row['sample_id']: row for row in manifest['samples']}
    if len(actual) != len(manifest['samples']) or set(actual) != set(expected):
        raise ValueError('Gray collection has duplicate, missing or extra samples')
    source = {sample['sample_id']: sample for sample in samples}
    files = {}
    for sid, role in expected.items():
        row = actual[sid]
        if row['role'] != role:
            raise ValueError('Gray collection role changed: '+sid)
        sample = source[sid]
        if (sha(sample['json_path']) != row['source_metadata_sha256']
                or sha(sample['files']['x_ref']) != row['reference_sha256']
                or row['source_metadata_sha256'] != plan['dataset_metadata_sha256'][sid]):
            raise ValueError('Original source identity changed: '+sid)
        relative = Path(row['png'])
        path = (manifest_path.parent/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(manifest_path.parent):
            raise ValueError('Gray image must stay inside portable collection')
        if sha(path) != row['png_sha256']:
            raise ValueError('Gray image changed: '+sid)
        with Image.open(path) as image:
            if image.size != (1920,1080) or image.mode != 'RGB':
                raise ValueError('Expected full-resolution RGB gray capture: '+sid)
            image.load()
        files[sid] = path
    counts = {role: sum(r == role for r in expected.values()) for role in ('train','validation','monitored')}
    if manifest['role_counts'] != counts:
        raise ValueError('Collection role counts disagree')
    return files, manifest


class LitGrayDataset(TACODataset):
    """Keep original sample indices while failing on any uncaptured gray input.

    Replaces only x_gray. RGB targets, textures, depth, masks and calibrated
    camera conversion continue through the existing dataset implementation.
    Monitored views remain separate in the frozen plan and are never training
    candidates. An incomplete collection is rejected before any model is run.
    """
    def __init__(self, movie_dir, texture_dir, *, gray_manifest, source_plan, **kwargs):
        if float(kwargs.get('ue_units_per_obj_unit',100.)) != 100.:
            raise ValueError('Lit-gray adaptation requires calibrated scale 100')
        kwargs['ue_units_per_obj_unit'] = 100.
        super().__init__(movie_dir, texture_dir, **kwargs)
        self.gray_files, self.gray_manifest = validate_gray_manifest(gray_manifest, source_plan, self.samples)
        self.gray_manifest_path = Path(gray_manifest).resolve()

    def __getitem__(self, index):
        sid = self.samples[index]['sample_id']
        if sid not in self.gray_files:
            raise ValueError('No verified lit-gray input; refusing old-gray fallback: '+sid)
        sample = super().__getitem__(index)
        sample['x_gray'] = self._read_rgb(self.gray_files[sid])
        if sample['x_gray'].shape != sample['x_ref'].shape:
            raise ValueError('Gray/reference size mismatch: '+sid)
        sample['gray_input_policy'] = GRAY_POLICY
        return sample
