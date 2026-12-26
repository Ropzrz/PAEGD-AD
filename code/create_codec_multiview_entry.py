"""Prepare exact-codec12/6 optimizer controls, blocked until real UE gate passes."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def replace_once(text,before,after):
    assert text.count(before)==1,before
    return text.replace(before,after)


def main():
    text=(ROOT/'attack_lit_gray_multiview_control.py').read_text(encoding='utf-8')
    text=replace_once(text,'from editable_regions import REGION_POLICY, render_editable_scene','from editable_regions import REGION_POLICY, render_editable_scene\nfrom ue_codec_client import UECodecClient')
    text=replace_once(text,"    p.add_argument('--attack-split', type=Path, required=True)","    p.add_argument('--codec-session', type=Path, required=True)\n    p.add_argument('--attack-split', type=Path, required=True)")
    start=text.index("    if (gate.get('status')")
    end=text.index("    args.train_indices =",start)
    gate_check="""    import json
    if (gate.get('status')!='accepted_codec_candidate_after_actual_ue_check'
        or gate.get('checkpoint_sha256')!=sha256(args.checkpoint)
        or gate.get('attack_split_sha256')!=sha256(args.attack_split)):
        raise ValueError('Real UE exact-codec candidate gate required; pending or failed gates cannot expand')
    for key in ['actual_ue_review','protocol','retention_review','small_attack_summary']:
        if sha256(Path(gate[key+'_file']))!=gate[key+'_sha256']:
            raise ValueError('Gate source changed: '+key)
    native_gate=json.loads(Path(gate['actual_ue_review_file']).read_text())
    if (native_gate.get('status')!='completed_actual_same_png_codec_candidate_comparison'
        or native_gate.get('checkpoint_sha256')!=sha256(args.checkpoint)
        or not native_gate.get('candidate_ue_improvement_exceeds_repeat_variability')
        or not native_gate.get('geometry_material_review_passed')):
        raise ValueError('Actual same-PNG improvement and image review required before expansion')
    retention=json.loads(Path(gate['retention_review_file']).read_text())
    if (retention.get('status')!='accepted_frozen_reference_retention_for_bounded_codec_gradient_probe'
        or retention.get('checkpoint_sha256')!=sha256(args.checkpoint)):
        raise ValueError('Original61 retention and codec architecture evidence required')
    if (args.steps!=240 or args.lr!=.006 or args.seed!=2026 or args.init_index!=4386
        or args.objective!='all_classes_iop' or args.iop_threshold!=.6 or args.iou_threshold!=.45
        or args.beta!=.01 or args.smooth_weight!=.1 or args.kernel_size!=3
        or args.tv_weight!=0 or args.anchor_weight!=0 or args.imgsz!=640):
        raise ValueError('Both independent optimizer controls use the same fixed240 budget/loss/initialization')
    expected_requests=args.steps+2*(len(split['optimization_ids'])+len(split['independent_attack_test_ids']))
    session_config=json.loads((args.codec_session/'session.json').read_text())
    if (session_config['max_requests']!=expected_requests
        or session_config['gate_review_sha256']!=sha256(args.gate_review)
        or session_config['optimizer']!=args.optimizer
        or session_config['attack_split_sha256']!=sha256(args.attack_split)):
        raise ValueError('Codec session must bind this optimizer, frozen split, actual UE gate and full request budget')
    codec=UECodecClient(args.codec_session)
"""
    text=text[:start]+gate_check+text[end:]
    text=replace_once(text,"'attack_lit_gray_multiview_control.py', 'paper_projected_adam.py'","'attack_lit_gray_multiview_codec.py', 'create_codec_multiview_entry.py', 'attack_lit_gray_multiview_control.py', 'ue_codec_client.py', 'ue_codec_online_editor.py', 'paper_projected_adam.py'")
    text=replace_once(text,"    def render_scene(tex, index):\n        sample = samples[index]","    def render_scene(tex, index):\n        tex=codec.forward(tex,straight_through=torch.is_grad_enabled() and tex.requires_grad)\n        sample = samples[index]")
    text=replace_once(text,"    report['region_metric'] =", "    report.update(codec_policy='ue55_actual_platform_bc1_png512_identity_surrogate_v1', codec_session_sha256=sha256(args.codec_session/'session.json'), expected_codec_requests=expected_requests, old_strict_bidirectional_gate_passed=False, attack_transfer_validated=False, independent_generalization_validated=False)\n    report['region_metric'] =")
    text=replace_once(text,"        report['evaluations']['initial'] = evaluate(initial, 'initial')","        report['evaluations']['initial'] = evaluate(initial, 'initial')\n        if report['exported_texture_sha256']['initial']!='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f':\n            raise ValueError('Initialization changed from preserved control')")
    text=replace_once(text,"        report['status'] = 'completed'","        if codec.next_id!=expected_requests:raise ValueError('Incomplete codec request count')\n        report['codec_requests_complete']=codec.next_id\n        report['status'] = 'completed'")
    destination=ROOT/'attack_lit_gray_multiview_codec.py'
    assert not destination.exists(),'Preserve existing experiment source'
    compile(text,str(destination),'exec');destination.write_text(text,encoding='utf-8')


if __name__=='__main__':main()
