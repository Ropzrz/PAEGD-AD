"""Meaningful CPU-only checks for the new role/budget/geometry-transform contract."""
from stage_common import *
import collections
import datetime
import torch
from transforms import transform
from calibration import calibrated_image


def main():
    checks = []
    assert len(TRAIN) == 32 and len(VALID) == 8 and len(FINAL) == 16
    assert len(set(ALL)) == 56 and set(SPLIT['training_original12']) <= set(TRAIN)
    assert not set(FINAL) & set(SPLIT['excluded_test_ids'])
    checks.append('disjoint32/8/16,original12 retained,all historical/313 test exclusions')
    for az in range(8):
        rows = [SPLIT['rows'][sid] for sid in FINAL if SPLIT['rows'][sid]['azimuth_bin'] == az]
        assert len(rows) == 2 and len({row['distance_bin'] for row in rows}) == 2
    checks.append('independent16 cover exactly8 directions times2 distances')
    schedule = load(B / 'transform_schedule.json')['rows']
    assert len(schedule) == 2560 and CFG['codec_requests'] == 4 * 641
    counter = collections.Counter()
    for index, row in enumerate(schedule):
        assert row['step'] == index + 1 and row['sample_id'] == TRAIN[index % 32]
        counter[row['sample_id'], row['transform_index']] += 1
    assert len(counter) == 32 * 8 and set(counter.values()) == {10}
    assert sum(v for k, v in CFG['new_native_budget'].items() if k != 'maximum_total') == 372
    checks.append('2560 updates,80 visits/view,10 visits/view/transform,2564codec,372UE exact budget')
    torch.set_num_threads(4)
    mask = torch.zeros((1, 1, 640, 640))
    mask[..., 190:431, 110:501] = 1
    target = torch.tensor([110., 190., 501., 431.])
    for spec in CFG['augmentation']['conditions']:
        image = torch.full((1, 3, 640, 640), .4, requires_grad=True)
        output, bbox, transformed_mask = transform(image, target, mask, spec)
        ys, xs = torch.where(transformed_mask.squeeze())
        expected = torch.tensor([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float()
        assert torch.equal(bbox, expected) and output.shape == image.shape
        assert output.min() >= 0 and output.max() <= 1 and torch.allclose(output * 255, (output * 255).round(), atol=2e-5, rtol=0)
        output.mean().backward()
        assert image.grad is not None and torch.isfinite(image.grad).all() and image.grad.sum() > 0
    checks.append('all8 transforms: exact mask-derived bbox,RGB8 finite bounded values,nonzero finite synthetic image gradient')
    p = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(0))
    u = (torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(1)) * 255).round() / 255
    m = torch.zeros((1, 1, 32, 32)); m[..., 5:28, 5:28] = 1
    assert torch.equal(calibrated_image(p, p, u, m), u)
    live = p.clone().requires_grad_()
    calibrated_image(live, p, u, m).sum().backward()
    assert torch.all(live.grad * (1 - m) == 0)
    checks.append('synthetic exact UE-anchor input restoration and zero editable-exterior gradient')
    verify_sources()
    result = {'status': 'passed', 'checks': checks, 'check_count': len(checks),
              'source_sha256': sha(__file__), 'new_UE_frames': 0, 'real_texture_updates': 0,
              'test_RGB_reads': 0, 'synthetic_image_backprop_is_not_real_texture_optimization': True,
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save(B / 'evidence/contract_tests.json', result)
    print(result['status'], result['check_count'])


if __name__ == '__main__':
    main()
