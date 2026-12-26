"""Package the selected texture and sealed per-position results."""
import argparse
from pathlib import Path
import shutil

from plan_final_production import read, sha, write


def cross_host_repeats(frames):
    import numpy as np
    from PIL import Image

    native = {(row['view_id'], row['condition'], row['domain']): row for row in frames if 'native_host' in row}
    results = []
    for (view, condition, domain), first in sorted(native.items()):
        if domain != 'UE1':
            continue
        second = native.get((view, condition, 'UE2'))
        if second is None or first['native_host'] == second['native_host']:
            continue
        pixels = []
        for row in (first, second):
            source = row['image']
            assert sha(source['path']) == source['sha256']
            with Image.open(source['path']) as frame:
                pixels.append(np.asarray(frame.convert('RGB'), dtype=np.int16))
        difference = np.abs(pixels[0] - pixels[1])
        results.append({'view_id': view, 'condition': condition,
                        'hosts': [first['native_host'], second['native_host']],
                        'receipt_sha256': [first['native_receipt_sha256'], second['native_receipt_sha256']],
                        'resident_levels': [first['resident_level'], second['resident_level']],
                        'rgb_mae': float(difference.mean()), 'rgb_p99': float(np.quantile(difference, .99))})
    return results


def rate(success, denominator):
    n, total = len(success), len(denominator)
    return f'{n}/{total} ({n / total:.1%})' if total else '0/0（无分母）'


def summarize(name, cohort):
    if cohort is None:
        return [f'{name} 无完整配对视角。', '']
    lines = [f'### {name}', '', f'完整配对 {cohort["views"]} 个视角。', '',
             '| 指标 | BF→F 双域 | I→F 双域 | 新增 | 丢失 | 净增益 |',
             '|---|---:|---:|---:|---:|---:|']
    for endpoint, label in (('vehicle', '车辆抑制'), ('region', '全类别区域清除')):
        row = cohort['endpoints'][endpoint]
        bf = rate(row['BF_to_F_dual_success'], row['BF_dual_denominator'])
        initial = rate(row['I_to_F_dual_success'], row['I_dual_denominator'])
        lines.append(f'| {label} | {bf} | {initial} | {len(row["added_vs_I_on_BF_cohort"])} | '
                     f'{len(row["lost_vs_I_on_BF_cohort"])} | {row["net_vs_I"]:+d} |')
    lines.extend(('', '| 纹理 | PRN AP@0.5 / ADR | UE1 AP@0.5 / ADR | UE2 AP@0.5 / ADR | 合并 UE AP@0.5 / ADR |',
                  '|---|---:|---:|---:|---:|'))
    for condition in ('BF', 'I', 'F'):
        data = cohort['metrics'][condition]
        values = [f'{data[domain]["AP50"]:.4f} / {data[domain]["ADR"]:.4f}'
                  for domain in ('PRN', 'UE1', 'UE2', 'UE_pooled')]
        lines.append('| ' + ' | '.join([condition, *values]) + ' |')
    return lines + ['']


def main():
    parser = argparse.ArgumentParser()
    for name in ('sealed_inputs', 'evaluation', 'panels_manifest', 'exposure_audit', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--holdout', required=True, type=Path)
    args = parser.parse_args()
    spec, evaluation, panels, exposures = map(
        read, (args.sealed_inputs, args.evaluation, args.panels_manifest, args.exposure_audit))
    holdout_path = args.holdout.resolve(strict=True)
    holdout = read(holdout_path)
    assert spec['source_hashes'][str(holdout_path)] == sha(holdout_path)
    assert set(holdout['views']) == set(spec['views'])
    assert set(holdout['coverage']) == set(evaluation['per_position']) == {'reserve_2', 'reserve_4'}
    for role, coverage in holdout['coverage'].items():
        assert coverage['n'] == evaluation['per_position'][role]['frozen_views']
    seal = sha(args.sealed_inputs)
    assert spec['role'] == 'final_heldout_only' and spec['selection_frozen']
    assert evaluation['sealed_inputs_sha256'] == panels['sealed_inputs_sha256'] == seal
    selection_path = spec['selection_receipt']['path']
    assert sha(selection_path) == spec['selection_receipt']['sha256']
    selection = read(selection_path)
    texture = spec['textures']['F']
    assert sha(texture['path']) == texture['sha256'] == selection['F_png_sha256']
    chosen = selection['selected']
    assert set(exposures['routes']) == {'A', 'B'}
    assert all(row['steps'] == 4000 and row['exposures']['PRN'] == 8000 for row in exposures['routes'].values())
    checkpoint, = [row for row in exposures['routes'][chosen['route']]['checkpoints']
                   if row['step'] == chosen['step']]
    assert checkpoint['png_sha256'] == texture['sha256']
    assert {row['view_id'] for row in panels['panels']} == set(spec['views'])
    for row in panels['panels']:
        filename = Path(row['file'])
        assert filename.name == str(filename) and filename.suffix == '.png'
        assert sha(args.panels_manifest.parent / filename) == row['sha256']
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    (out / 'panels').mkdir()
    sources = {out / 'F.png': texture['path'], out / 'evaluation.json': args.evaluation,
               out / 'exposures.json': args.exposure_audit, out / 'selection.json': selection_path,
               out / 'panels/manifest.json': args.panels_manifest, out / 'holdout_freeze.json': holdout_path}
    sources.update({out / 'panels' / row['file']: args.panels_manifest.parent / row['file']
                    for row in panels['panels']})
    for destination, source in sources.items():
        shutil.copyfile(source, destination)
        assert sha(destination) == sha(source)
    cross_host = cross_host_repeats(spec['frames'])
    write(out / 'cross_host_repeats.json', cross_host)
    lines = ['# 全纹理多位置独立评价', '',
             f'工程门槛{"通过" if evaluation["engineering_accepted"] else "未通过"}。'
             f'唯一F来自路线{chosen["route"]}第{chosen["step"]}步，'
             f'A的纯代理选择为第{selection["A_proxy_choice"]["step"]}步。', '',
             f'两路线各完成4000步和8000次PRN曝光，B另有{exposures["routes"]["B"]["exposures"]["UE"]}次UE曝光。', '',
             'ADR使用conf=.25，AP另以conf=.001取框，车辆匹配IoU≥.5。逐视角分母与全图框敏感性在JSON中。', '']
    lines.extend(summarize('合并位置', evaluation['combined']))
    for role, row in evaluation['per_position'].items():
        lines.extend(summarize(f'{role}，冻结 {row["frozen_views"]} 个视角', row['complete']))
    lines.append('### 冻结视角覆盖')
    lines.append('')
    for role, coverage in holdout['coverage'].items():
        missing = '、'.join(map(str, coverage['missing_azimuth_bins'])) or '无'
        distances = coverage['distance_counts']
        lines.append(f'- {role} 共 {coverage["n"]} 个视角，近距 {distances["near"]} 个，'
                     f'远距 {distances["far"]} 个。缺失方位 {missing}。')
    lines.extend(('', '[留出视角及技术排除清单](holdout_freeze.json)', ''))
    lines.append(f'两轮原生图来自不同主机的观测有 {len(cross_host)} 对。'
                 '配对主机、驻留 mip 和 8 位 RGB 像素差异见 [跨主机配对记录](cross_host_repeats.json)。')
    lines.extend((f'不完整视角 {len(evaluation["incomplete_view_ids"])} 个，技术缺失观测 '
                  f'{len(spec["missing_observations"])} 张，驻留差异 {len(spec["mip_differences"])} 张。', '',
                  '[唯一纹理](F.png) · [检测图清单](panels/manifest.json) · [完整评价](evaluation.json) · '
                  '[选择记录](selection.json) · [曝光记录](exposures.json)', ''))
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write(out / 'DELIVERY_SHA256.json', {str(path.relative_to(out)): sha(path)
                                       for path in sorted(out.rglob('*')) if path.is_file()})


if __name__ == '__main__':
    main()
