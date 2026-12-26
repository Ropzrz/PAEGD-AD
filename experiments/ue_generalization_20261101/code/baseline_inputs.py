"""Finite source-level review of all92 new and36 reused baseline native images."""
from stage_common import *
from native_capture import inspect
import math
from PIL import Image


def verify_row(row, texture_sha):
    sid = row['sample_id']
    assert sid in TRAIN + VALID and row['texture_sha256'] == texture_sha
    assert row['configuration'] == CFG['formal'] and sha(row['png']) == row['png_sha256']
    folder = Path(row['png']).parents[2]
    label = row['label']
    bindingfile = folder / (label + '_texture_binding.json')
    postfile = folder / (label + '_post_draw.json')
    tracefile = folder / (label + '_draw_trace.jsonl')
    assert sha(bindingfile) == row['binding_sha256'] and sha(postfile) == row['post_sha256']
    assert sha(tracefile) == row['trace_sha256']
    binding, post = load(bindingfile), load(postfile)
    assert binding['png_sha256'] == texture_sha and binding['srgb'] and binding['address'] == 'repeat'
    assert not binding['assets_saved'] and {item['slot'] for item in binding['bindings']} == {0, 3}
    assert post['success'] and not post['assets_saved'] and post['rhi_format'] == 'PF_DXT1' and post['rhi_srgb_flag']
    width = 512 // (2 ** row['resident_level'])
    assert post['rhi_width'] == post['rhi_height'] == width
    editor = load(folder / (label + '_editor_result.json'))
    assert editor['status'] == 'completed' and editor['native_success']
    assert editor['profile_sha256'] == 'b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
    trace = [__import__('json').loads(line) for line in tracefile.read_text().splitlines() if line.strip()]
    trace = [r for r in trace if r['unscaled_view_width'] == 1920 and r['unscaled_view_height'] == 1080 and not r['scene_capture']][-10:]
    assert len(trace) == 10
    pos = load(SPLIT['rows'][sid]['metadata'])['camera_position']
    for r in trace:
        assert r['rhi_width'] == r['rhi_height'] == width and abs(r['view_material_texture_mip_bias'] + .3) < 1e-6
        assert all(abs(r[k] - v) < 1e-3 for k, v in zip(['origin_x', 'origin_y', 'origin_z'], pos))
    with Image.open(row['png']) as image:
        assert image.size == (1920, 1080)
        image.verify()
    return {'sample_id': sid, 'png': row['png'], 'png_sha256': row['png_sha256'],
            'original_collection_status': load(folder / 'status.json')['status'],
            'successful_member_of_original_folder': True, 'source_folder_status_not_rewritten': True}


def build():
    acquisition = Path(load(B / 'baseline_launch.json')['output'])
    state = load(acquisition / 'status.json')
    assert state['status'] == 'completed92_baselines_pending_actual_visual_and_optimization_preflight'
    assert state['new_UE_frames'] == 92
    new = load(acquisition / 'baseline_metrics.json')['rows']
    for folder in state['native_folders'].values():
        inspect(folder)
    anchors = load(B / 'initial_calibration_sources.json')['anchors']
    training = {sid: {'BF': anchors[0]['rows'][sid]['native'], 'I': anchors[1]['rows'][sid]['native']} for sid in TRAIN}
    validation = {sid: {'BF': [new['validation_bf_r1'][sid], new['validation_bf_r2'][sid]],
                        'I': [new['validation_I_r1'][sid], new['validation_I_r2'][sid]]} for sid in VALID}
    verified = []
    for sid, conditions in {**training, **validation}.items():
        for condition, rows in conditions.items():
            expected = CFG['original_bf_sha256'] if condition == 'BF' else CFG['initial_png_sha256']
            assert len(rows) == (1 if sid in TRAIN and condition == 'BF' else 2)
            for row in rows:
                verified.append(verify_row(row, expected))
    paths = [row['png'] for row in verified]
    assert len(paths) == len(set(paths)) == 128
    result = {'status': 'passed92_new_plus36_cached_native_source_contracts', 'training': training,
              'validation': validation, 'verified_rows': verified, 'new_frames': 92, 'cached_frames': 36,
              'source_sha256': sha(__file__), 'acquisition_metrics_sha256': sha(acquisition / 'baseline_metrics.json'),
              'initial_calibration_sources_sha256': sha(B / 'initial_calibration_sources.json'),
              'test_inputs_read': False}
    save(B / 'baseline_input_manifest.json', result)
    return result


def make_panels(result):
    from coverage_qa import panels
    root = B / 'baseline_QA'
    root.mkdir(exist_ok=False)
    output = []
    rows = result['training']
    output += panels(root / 'training_BF_I1', TRAIN, {s: [('originalbf', rows[s]['BF'][0]['png']), ('stageI_r1', rows[s]['I'][0]['png'])] for s in TRAIN})
    output += panels(root / 'training_I1_I2', TRAIN, {s: [('stageI_r1', rows[s]['I'][0]['png']), ('stageI_r2', rows[s]['I'][1]['png'])] for s in TRAIN})
    rows = result['validation']
    for i in range(2):
        output += panels(root / ('validation_r' + str(i + 1)), VALID,
                         {s: [('originalbf_r' + str(i + 1), rows[s]['BF'][i]['png']),
                              ('stageI_r' + str(i + 1), rows[s]['I'][i]['png'])] for s in VALID})
    assert len(output) == 28
    coverage = {r['png'] for panel in output for rows in panel['source_images'].values() for r in rows}
    assert coverage == {r['png'] for r in result['verified_rows']}
    save(root / 'manifest.json', {'panels': output, 'actual_visual_review_complete': False,
                                  'distinct_native_images': len(coverage), 'new': 92, 'cached': 36})


if __name__ == '__main__':
    verify_sources()
    make_panels(build())
