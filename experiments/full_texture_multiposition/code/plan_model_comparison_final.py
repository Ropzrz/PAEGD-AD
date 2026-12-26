"""Freeze one shared 24-view, four-texture, two-repeat UE comparison."""
import argparse
import hashlib
import json
from pathlib import Path
from portable_native_bindings import portable_bindings, portable_driver

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def write(path,value):
    with path.open('x',encoding='utf-8') as f: json.dump(value,f,indent=2)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('comparison',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
    root,base,out=a.root.resolve(),a.comparison.resolve(),a.output.resolve()
    stage=root/'experiments/full_texture_multiposition'
    holdout_path=stage/'next_holdout_gray_QA/holdout_reserve24_frozen.json'
    selection_path=base/'development_model_comparison/selection.json'
    protocol_path=base/'development_model_comparison/selection_protocol.json'
    contract_path=base/'attacks/contract.json'
    hold,selection,protocol,contract=map(read,(holdout_path,selection_path,protocol_path,contract_path))
    assert hold['frozen_before_optimization'] and hold['final_attack_results_read']==0
    assert selection['status']=='both_selected' and selection['final_holdout_detector_results_read']==0
    assert selection['protocol_sha256']==sha(protocol_path) and selection['development_ids']==protocol['development_ids']
    assert sha(contract['execution'])==contract['execution_sha256']==protocol['execution_sha256']
    assert len(hold['views'])==24 and not set(hold['views']) & set(selection['development_ids'])
    inherited_path=root/'experiments/ue_surface_gradient_20261105/input_freeze.json'; inherited=read(inherited_path)
    textures={'BF':inherited['original_bf'],'I':inherited['initial_texture']}
    for model,condition in [('a78','F_a78'),('retrained','F_retrained')]:
        chosen=selection['choices'][model]['selected'];step=chosen['step']
        ck=base/'attacks'/model/f'checkpoint_{step:04}.json';c=read(ck)
        assert protocol['checkpoints'][f'{model}_{step}']==sha(ck)
        assert c['png_sha256']==chosen['png_sha256'] and c['png']==chosen['png']
        assert selection['choices'][model]['model_sha256']==contract['models'][model]['sha256']
        assert sha(c['png'])==c['png_sha256'] and sha(c['codec_entry'])==c['codec_entry_sha256']
        textures[condition]={'png':c['png'],'png_sha256':c['png_sha256'],'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'codec_entry':c['codec_entry'],'codec_entry_sha256':c['codec_entry_sha256']}
    for v in textures.values(): assert sha(v['png'])==v['png_sha256']
    bases={'reserve_2':stage/'next_holdout_gray_QA/plans_dell','reserve_4':stage/'reserve4_sightlines/plans'}
    assert not out.exists();out.mkdir(parents=True)
    queue=[]
    for repeat,conditions in [(1,('BF','I','F_a78','F_retrained')),(2,('F_retrained','F_a78','I','BF'))]:
        ids=list(hold['views']); ids=ids if repeat==1 else list(reversed(ids))
        for sid in ids:
            row=hold['views'][sid];assert row['visual_and_numeric_QA_passed'] and row['role'] in bases
            template_path=bases[row['role']]/sid/'plan.json';assert sha(template_path)==row['production_plan_sha256']
            template=read(template_path);assert template['profile_sha256']==inherited['production_profile_sha256']
            assert template['stage_request']['view_id']==sid and template['stage_request']['role']==row['role']
            original,=template['jobs']
            for condition in conditions:
                label=f'{sid}_{condition}_r{repeat}';folder=out/label;folder.mkdir()
                tex=textures[condition]
                job={**original,'label':label,'variant':condition,'texture_replay':{**original['texture_replay'],'png':tex['png'],'png_sha256':tex['png_sha256'],'transient_namespace':'/Game/TACOReplay/LitAttackTransient_Comparison_'+label}}
                inputs=(template_path,holdout_path,selection_path,protocol_path,contract_path,inherited_path,Path(tex['png']),Path(__file__))
                bindings={**portable_bindings(template['bound_dependencies']),**{str(p.resolve()):sha(p) for p in inputs}}
                plan={**template,'driver_sha256':portable_driver(template),'jobs':[job],'stage_request':{**template['stage_request'],'condition':condition,'repeat':repeat},'bound_dependencies':bindings}
                plan_path=folder/'plan.json';write(plan_path,plan)
                queue.append({'view_id':sid,'condition':condition,'repeat':repeat,'plan':str(plan_path),'plan_sha256':sha(plan_path)})
    assert len(queue)==192 and len({(x['view_id'],x['condition'],x['repeat']) for x in queue})==192
    write(out/'queue.json',{'kind':'model_comparison_final','holdout_sha256':sha(holdout_path),'selection_sha256':sha(selection_path),
                           'selected_textures':textures,'planned_native_frames':192,'coverage_by_position':hold['coverage'],'queue':queue})
if __name__=='__main__':main()
