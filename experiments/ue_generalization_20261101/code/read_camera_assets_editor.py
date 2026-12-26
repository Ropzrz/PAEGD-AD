"""Read saved camera channels/FOV only. No MRQ, image calls or asset saves."""
from pathlib import Path
import os
import json
import hashlib
import unreal as u

R = Path('/data/zhurunze/TACO_Reproduction')
B = R / 'experiments/ue_generalization_20261101'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
role = os.environ['TACO_PREPARE_ROLE']
assert role in ['train_validation', 'test']
assetsfile = B / ('prepared_assets_' + role + '.json')
assets = json.loads(assetsfile.read_text())
assert not assets['original_assets_saved']
if role == 'test':
    selected = json.loads((B / 'selected_png_freeze.json').read_text())
    assert selected['optimization_steps_completed'] == 2560 and sha(selected['png']) == selected['png_sha256']
rows = []
for row in assets['views']:
    sid = row['sample_id']
    meta = R / 'MovieRenders' / sid / ('LS_TruckRendering_' + sid + '.json')
    view = json.loads(meta.read_text())
    assert sha(meta) == row['metadata_sha256']
    sequence = u.load_asset(row['sequence'])
    assert sequence is not None
    pitch, yaw, roll = view['camera_rotation']
    expected = [*view['camera_position'], roll, pitch, yaw, 1., 1., 1.]
    transforms, fovs = [], []
    for binding in sequence.get_bindings():
        for track in binding.get_tracks():
            if isinstance(track, u.MovieScene3DTransformTrack):
                sections = track.get_sections()
                assert len(sections) == 1
                channels = list(sections[0].get_all_channels())
                assert len(channels) == 9
                actual = [float(channel.get_default()) for channel in channels]
                assert all(abs(a - e) < 1e-6 for a, e in zip(actual, expected))
                transforms.append(actual)
            if isinstance(track, u.MovieSceneFloatTrack) and str(track.get_property_name()) == 'FieldOfView':
                sections = track.get_sections()
                assert len(sections) == 1
                channels = list(sections[0].get_all_channels())
                assert len(channels) == 1 and abs(float(channels[0].get_default()) - 90.) < 1e-6
                fovs.append(float(channels[0].get_default()))
    assert len(transforms) == len(fovs) == 1
    rows.append({'sample_id': sid, 'sequence': row['sequence'], 'metadata_sha256': sha(meta),
                 'actual_saved_transform_xyz_roll_pitch_yaw_scale': transforms[0], 'actual_saved_FOV': fovs[0]})
report = {'status': 'passed_actual_saved_camera_position_rotation_FOV_readback', 'role': role,
          'rows': rows, 'assets_manifest_sha256': sha(assetsfile), 'source_sha256': sha(__file__),
          'MRQ_or_image_calls': 0, 'assets_saved': False,
          'scope': 'Saved asset channels; actual draw origin checked separately; actual draw rotation matrix not directly measured.'}
(B / 'evidence' / (role + '_camera_asset_readback.json')).write_text(json.dumps(report, indent=2) + '\n')
u.log('TACO_GENERALIZATION_CAMERA_READBACK_COMPLETE_NO_MRQ_NO_SAVE')
