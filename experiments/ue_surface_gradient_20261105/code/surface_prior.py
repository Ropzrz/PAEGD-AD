"""Load frozen a78 with the current optimization, development or final context."""

import sys

import numpy as np
from PIL import Image
import torch

from freeze_inputs import PREVIOUS, R, SHARED, STAGE, checked, load, sha
from surface_metrics import allow_view

sys.path[:0] = [str(PREVIOUS / 'code'), str(R / 'code')]
from a78_prior_execution import A78Prior
from attack_losses import letterbox_target, mask_target_box


class SurfacePrior(A78Prior):
    """The original scene, sampling and model methods operate on bound inputs."""

    def __init__(self, ids, device='cuda:0'):
        # Loading with an empty cohort initializes the same network and frozen
        # state snapshot. This subclass then supplies stage-specific context.
        super().__init__([], device=device)
        self.ids = tuple(ids)
        ids = self.ids
        assert len(self.ids) == len(set(self.ids)) and self.ids
        inputs = self.bound(STAGE / 'input_freeze.json')
        self.cameras = {}
        self.rows = {}
        self.levels = {}
        historical = set(inputs['optimization_ids']) | set(inputs['development_ids'])
        if set(ids) - historical:
            assert set(ids).isdisjoint(historical)
            for sid in ids:
                allow_view(sid)
            gate = self.bound(STAGE / 'final_technical_QA_freeze.json')
            assert gate['full16_coverage'] and set(ids) == set(gate['valid_ids'])
            path = STAGE / 'pool_context_manifest.json'
            checked(path, gate['context_sha256'])
            rows = self.bound(path)['rows']
            for sid in ids:
                self.add_context(sid, rows[sid])
        else:
            dev = self.bound(PREVIOUS / 'pool_context_manifest.json')['rows']
            cameras = self.bound(SHARED / 'input_cache_20261102_023042_UTC/manifest.json')['cameras']
            source = self.bound(SHARED / 'data/source_review_and_split.json')['groups']
            for sid in ids:
                if sid in inputs['development_ids']:
                    self.add_context(sid, dev[sid])
                    continue
                records = [row for group in source.values() for row in group if row['sample_id'] == sid]
                level, = {row['resident_level'] for row in records}
                self.cameras[sid] = cameras[sid]
                self.rows[sid] = {'inputs': records[-1]['inputs']}
                self.levels[sid] = level
        for sid in ids:
            camera = self.cameras[sid]
            for key, digest in [('file', 'sha256'), ('geometry', 'geometry_sha256')]:
                self.bind(camera[key], camera[digest])
            for item in self.rows[sid]['inputs'].values():
                self.bind(item['path'], item['sha256'])
            with Image.open(self.rows[sid]['inputs']['target_mask']['path']) as image:
                target = torch.from_numpy(np.array(image.convert('L'), copy=True))[None, None].float() / 255
            self.targets[sid] = letterbox_target(mask_target_box(target), (1080, 1920), 640).to(device)

    def bind(self, path, digest):
        checked(path, digest)
        self.bindings[str(path)] = digest

    def bound(self, path):
        self.bind(path, sha(path))
        return load(path)

    def add_context(self, sid, row):
        self.cameras[sid] = {'file': row['camera_cache'], 'sha256': row['camera_cache_sha256'],
                             'geometry': row['geometry'], 'geometry_sha256': row['geometry_sha256']}
        self.rows[sid] = {'inputs': row['inputs']}
        self.levels[sid] = row['resident_level']
