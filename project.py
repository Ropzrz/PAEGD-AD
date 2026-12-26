"""Small stdlib-only project entry point and legacy-path locator."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

for _stream in (sys.stdout,sys.stderr):
    if hasattr(_stream,'reconfigure'):_stream.reconfigure(encoding='utf-8',errors='backslashreplace')

ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'archive/cleanup_20261030/plan.json'
ALIASES={'train':'train_prn_full','render':'render_prn_sample','audit':'audit_prn','compare':'compare_current_prn','attack':'attack_lit_gray_texture','regions':'preview_material_regions'}

def plan():return json.loads(PLAN.read_text(encoding='utf-8'))
def matches(name):
    name=name.replace('\\','/').removeprefix('./')
    prefix=str(ROOT).replace('\\','/')+'/'
    if name.startswith(prefix):name=name[len(prefix):]
    records=plan()['files'];exact=[x for x in records if x['old']==name]
    if exact:return exact
    for row in sorted(plan().get('directory_moves',[]),key=lambda x:len(x['old']),reverse=True):
        if name==row['old'] or name.startswith(row['old']+'/'):
            return [{'old':name,'new':row['new']+name[len(row['old']):]}]
    return [x for x in records if Path(x['old']).name==name]
def locate(name):
    rows=matches(name)
    if not rows:
        p=(ROOT/name).resolve()
        if p.is_relative_to(ROOT) and p.exists():print(p);return 0
        print('Not in the relocation index:',name);return 1
    for row in rows:
        target=row['new'];physical,separator,member=target.partition('::')
        print(row['old']+' -> '+str(ROOT/physical)+((' :: '+member) if separator else ''))
    return 0
def doctor():
    errors=[];files=list((ROOT/'code').glob('*.py'));modules={p.stem for p in files}
    original={Path(x['old']).stem for x in plan()['files'] if '/' not in x['old'] and x['old'].endswith('.py')}
    for p in files:
        try:tree=ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
        except SyntaxError as e:errors.append(str(e));continue
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.Import):names=[x.name.split('.')[0] for x in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:names=[node.module.split('.')[0]]
            elif isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value.endswith('.py'):names=[Path(node.value).stem]
            for name in names:
                if name in original and name not in modules:errors.append(f'{p.name}: missing sibling {name}.py')
    for name in ['MovieRenders','images','Truck','material_alignment','ue_transfer','prn_region_adapt','prn_weights_paperloss100_tmux','yolov8x.pt']:
        if not (ROOT/name).exists():errors.append('Missing preserved resource: '+name)
    result={'layout_ok':not errors,'code_files_parsed':len(files),'errors':sorted(set(errors)),
        'python':sys.executable,'optional_runtime_available':{n:importlib.util.find_spec(n) is not None for n in ['numpy','PIL','torch','pytorch3d']},
        'scope':'Static layout/import/resource checks only. Does not allocate GPU, train, rerun UV checks, render UE or assert model accuracy.'}
    print(json.dumps(result,ensure_ascii=False,indent=2));return int(bool(errors))
def shared_corrector_status(folder):
    """Current shared stage takes priority over historical completion metadata."""
    completion=folder/'completion_status.json'
    if completion.is_file():
        data=json.loads(completion.read_text(encoding='utf-8'))
        evidence=data.get('verified_completion_evidence',{})
        revised_contract=(data.get('requirement_schema')=='user_authorized_post_original16_A01_revision'
            and data.get('all_authorized_revised_requirements_verified') is True
            and data.get('original16_and_A01_passed') is False)
        if len(evidence)<5 or not (data.get('all_seven_requirements_verified') is True or revised_contract):
            print('Shared-stage completion metadata has not passed the full publication contract.');return 1
        for name,digest in evidence.items():
            path=(ROOT/name).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                print('Missing or changed shared-stage completion evidence:',name);return 1
        selected=json.loads((folder/'selected_texture_freeze.json').read_text(encoding='utf-8'))
        png=folder/'frozen/selected.png'
        if not png.is_file() or hashlib.sha256(png.read_bytes()).hexdigest()!=selected['png_sha256']:
            print('Missing or changed shared-stage selected PNG:',png);return 1
        print(json.dumps(data,indent=2));return 0
    result={'current_experiment':'shared_corrector_20261102','status':'active_experiment_not_completed',
            'previous_stage_completion_is_historical':True,
            'independent_attack_or_generalization_success_not_yet_published':True}
    runtime=folder/'analysis/runtime_snapshot.py'
    revised_pointer=folder/'current_revised_evaluation.json'
    if revised_pointer.is_file():
        pointer=json.loads(revised_pointer.read_text(encoding='utf-8'))
        revised=folder/'revised_evaluation_15_20261102'
        launch=revised/'stage_launch.json'
        if not launch.is_file() or hashlib.sha256(launch.read_bytes()).hexdigest()!=pointer['stage_launch_sha256']:
            print('Missing or changed revised evaluation launch:',launch);return 1
        runtime=revised/'analysis/runtime_snapshot.py'
        result.update(current_revision_title=pointer['title'],revised_evaluation_folder=str(revised))
    if os.name!='nt' and str(ROOT)=='/data/zhurunze/TACO_Reproduction' and runtime.is_file():
        run=subprocess.run([sys.executable,str(runtime)],cwd=ROOT,capture_output=True,text=True)
        if run.returncode:
            print(run.stderr or run.stdout);return run.returncode
        result.update(status_source='actual_server_PID_and_bounded_worker_snapshot',runtime=json.loads(run.stdout))
    else:
        result.update(status_source='local_snapshot_only_not_live_PID_verification',
            server_status_command='ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"')
        snapshot_folder=folder
        amendment=folder/'current_amendment.json'
        if revised_pointer.is_file():
            snapshot_folder=folder/'revised_evaluation_15_20261102'
            result['current_revision_snapshot']=json.loads(revised_pointer.read_text(encoding='utf-8'))
        elif amendment.is_file():
            pointer=json.loads(amendment.read_text(encoding='utf-8'))
            if pointer.get('status')=='explicitly_approved_frozen_launched_A01':
                snapshot_folder=folder/'amendment_01_3530'
                launch=snapshot_folder/'stage_launch.json'
                if not launch.is_file() or hashlib.sha256(launch.read_bytes()).hexdigest()!=pointer['stage_launch_sha256']:
                    print('Missing or changed amendment launch snapshot:',launch);return 1
                result['current_amendment_snapshot']=pointer
        for key,name in [('last_local_stage_snapshot','stage_status.json'),('last_local_launch_manifest','stage_launch.json')]:
            if (snapshot_folder/name).is_file():result[key]=json.loads((snapshot_folder/name).read_text(encoding='utf-8'))
        selection=folder/'selected_corrector_freeze.json'
        if selection.is_file():
            chosen=json.loads(selection.read_text(encoding='utf-8'))['selected'];model=folder/'models/selected_1000.pt'
            result['selected_shared_corrector']={'step':chosen['step'],'checkpoint_sha256':chosen['checkpoint_sha256'],
                'portable_local_model_hash_verified':model.is_file() and hashlib.sha256(model.read_bytes()).hexdigest()==chosen['checkpoint_sha256']}
    print(json.dumps(result,indent=2));return 0

def surface_gradient_status(folder):
    """Read the live phase and existing handles without starting GPU work."""
    command = 'ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"'
    result = {'current_stage': folder.name, 'server_status_command': command}
    if os.name == 'nt' or str(ROOT) != '/data/zhurunze/TACO_Reproduction':
        result['status_source'] = 'local_project_files_use_server_command_for_live_status'
        print(json.dumps(result, indent=2))
        return 0

    def read(relative):
        try:
            return json.loads((folder / relative).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None

    def live(launch):
        if launch is None:
            return None
        process = Path('/proc') / str(launch['pid'])
        try:
            status = (process / 'status').read_text()
            argv = (process / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            return False
        command = launch.get('command') or launch['argv']
        return '\nState:\tZ' not in status and argv == [os.fsencode(arg) for arg in command]

    handles = {}
    for label, launch_name, output in (
        ('R01_independent', 'workflow_R01_independent_launch.json', 'workflow_R01_independent'),
        ('R01_final_technical', 'workflow_R01_final_technical_launch.json', 'workflow_R01_final_technical'),
        ('workflow_probe_resume', 'workflow_probe_resume_launch.json', 'workflow_probe_resume'),
        ('workflow_linear', 'workflow_linear_launch.json', 'workflow_linear'),
        ('workflow', 'workflow_launch.json', 'workflow'),
        ('aux_1541_linear', 'aux_linear_transport_launch.json', 'aux_linear_witness_1541'),
        ('aux_1541', 'aux_witness_launch.json', 'aux_witness_1541'),
        ('initial_I_1636', 'initial_I_1636_launch.json', 'initial_I_1636_production'),
    ):
        launch = read(launch_name)
        handles[label] = {'pid': launch['pid'] if launch else None, 'live': live(launch),
                          'state': read(f'{output}/status.json')}
    preflight = read('aux_witness_1541/gpu_preflight.json')
    a02 = read('runtime_resource_A02/queue_launch.json')
    if a02:
        technical = handles['R01_final_technical']['state']
        handles['A02_final_technical'] = {
            'pid': a02['pid'], 'live': live(a02),
            'state': technical if technical and technical['pid'] == a02['pid']
            else read('runtime_resource_A02/coordinator_status.json'),
        }
    revision = 'runtime_R01_4834'
    for label, launch_name, status_name in (
        ('R01_remaining_F01', 'remaining_F01_launch.json', 'remaining_F01_status.json'),
        ('R01_checkpoint', 'checkpoint_completion_launch.json', 'checkpoint_completion_status.json'),
        ('R01_segment', 'segment_supervisor_launch.json', 'segment_supervisor_status.json'),
        ('R01_remaining', 'remaining_launch.json', 'remaining_status.json'),
    ):
        launch = read(f'{revision}/{launch_name}')
        handles[label] = {'pid': launch['pid'] if launch else None, 'live': live(launch),
                          'state': read(f'{revision}/{status_name}')}
    for phase, status_name in (('technical', 'technical_status.json'),
                               ('evaluation', 'evaluation_supervisor_status.json')):
        launch = read(f'independent_T01/{phase}_launch.json')
        handles[f'T01_{phase}'] = {'pid': launch['pid'] if launch else None, 'live': live(launch),
                                   'state': read(f'independent_T01/{status_name}')}
    t02_attempts = sorted((folder / 'independent_T02').glob('attempt_[0-9][0-9]'))
    t02 = t02_attempts[-1].relative_to(folder).as_posix() if t02_attempts else None
    if t02:
        for phase, status_name in (('technical', 'technical_status.json'),
                                   ('evaluation', 'evaluation_supervisor_status.json')):
            launch = read(f'{t02}/{phase}_launch.json')
            if phase == 'evaluation' and (revised := read(f'{t02}/evaluation_P01_launch.json')):
                launch = revised
                status_name = 'evaluation_supervisor_P01_status.json'
            handles[f'T02_{phase}'] = {'pid': launch['pid'] if launch else None, 'live': live(launch),
                                       'state': read(f'{t02}/{status_name}')}
        p02 = read(f'{t02}/native_runtime_P02/launch.json')
        if p02:
            handles['T02_native_P02'] = {'pid': p02['pid'], 'live': live(p02),
                                         'state': read(f'{t02}/native_runtime_P02/status.json')}
    current = next((label for label in ('T02_native_P02', 'T02_evaluation', 'T02_technical',
                                        'T01_evaluation', 'T01_technical', 'R01_independent',
                                        'R01_final_technical', 'R01_remaining_F01',
                                        'R01_remaining', 'workflow_probe_resume', 'workflow_linear', 'workflow')
                    if handles.get(label, {}).get('pid')), None)
    optimization = (read(f'{revision}/segment_from_0640_status.json')
                    or read(f'{revision}/segment_from_0320_status.json') or read('run/status.json'))
    final_audit = read(f'{t02}/final_evaluation/formal_audit.json') if t02 else None
    if final_audit and final_audit.get('technical_complete'):
        outcome = final_audit['official_detection_outcomes']
        result['independent_evaluation_disposition'] = {
            'status': 'completed_accepted' if final_audit['engineering_accepted']
                      else 'completed_engineering_target_not_met',
            'formal_audit': f'{t02}/final_evaluation/formal_audit.json',
            'report': 'docs/T02_EVALUATION.md',
            'final_views': len(final_audit['final_ids']),
            'proxy_images': final_audit['proxy_verified'],
            'production_images': final_audit['production_verified'],
            'charged_attempts': final_audit['total_charged_attempts'],
            'budget_cap': final_audit['cap'],
            'BF_dual_domain_rates': outcome['engineering_BF_target']['rates'],
            'I_dual_domain_net_gain': {kind: row['net_gain_count']
                                       for kind, row in outcome['net_I_to_F_on_BF_cohort'].items()},
        }
    result.update(status_source='server_process_and_stage_files', handles=handles,
                  active_workflow=current,
                  initial_aux_last_preflight=({key: preflight[key] for key in
                                               ('status', 'utc', 'minimum_free_mib', 'stable_seconds', 'chosen')}
                                              if preflight else None),
                  optimization=optimization,
                  final_texture_choice=read('run/choice.json'),
                  a02_render_validation=read('runtime_resource_A02/validation_result.json'),
                  t01_gray_admission_wait=read('independent_T01/gray_2693/admission_wait.json'),
                  t02_attempt=t02,
                  independent_evaluation=((read(f'{t02}/final_evaluation/status.json') if t02 else None)
                                          or read('independent_T01/final_evaluation/status.json')
                                          or read('final_evaluation/status.json')))
    print(json.dumps(result, indent=2))
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('list',help='List retained code and common aliases')
    p=sub.add_parser('run',help='Run a retained script with project-root working directory');p.add_argument('script');p.add_argument('arguments',nargs=argparse.REMAINDER)
    p=sub.add_parser('locate',help='Resolve an original file/path without unpacking history');p.add_argument('name')
    p=sub.add_parser('show',help='Read an archived UTF-8 text file without restoring it');p.add_argument('original_path')
    p=sub.add_parser('extract',help='Restore one archived file to an explicitly named new output');p.add_argument('original_path');p.add_argument('output',type=Path)
    sub.add_parser('doctor',help='Static structure check; no GPU/model execution')
    sub.add_parser('status',help='Print current stage status; keep prior completions historical')
    a=parser.parse_args()
    if a.command=='list':
        print('Aliases: '+', '.join(k+'='+v+'.py' for k,v in ALIASES.items()))
        for p in sorted((ROOT/'code').glob('*.py')):print(p.name)
        return 0
    if a.command=='doctor':return doctor()
    if a.command=='status':
        surface = ROOT / 'experiments/ue_surface_gradient_20261105'
        if (surface / 'input_freeze.json').is_file():
            return surface_gradient_status(surface)
        loop=ROOT/'experiments/prn_ue_loop_20261103'
        if (loop/'design_freeze.json').is_file():
            runtime=loop/'code/runtime_snapshot.py'
            if os.name!='nt' and str(ROOT)=='/data/zhurunze/TACO_Reproduction' and runtime.is_file():
                process=subprocess.run([sys.executable,str(runtime)],cwd=ROOT,capture_output=True,text=True)
                if process.returncode:print(process.stderr or process.stdout);return process.returncode
                snapshot=json.loads(process.stdout)
                state=json.loads((loop/'stage_status.json').read_text(encoding='utf-8'))
                gray_launch=json.loads((loop/'gray_launch.json').read_text(encoding='utf-8'))
                gray_state=json.loads((Path(gray_launch['output'])/'status.json').read_text(encoding='utf-8'))
                snapshot['gray_successes']=gray_state.get('gray_successes',snapshot.get('gray_successes'))
                snapshot['physical_gpu']=state.get('physical_gpu')
                snapshot['run_dir']=state.get('output')
                admission=loop/'execution_admission.json'
                snapshot['source_implementation_admission_complete']=admission.is_file() and json.loads(admission.read_text())['source_freeze_sha256']==hashlib.sha256((loop/'execution_source_freeze.json').read_bytes()).hexdigest()
                snapshot['runtime_GPU_numerical_admission_passed']=bool(state.get('output') and (Path(state['output'])/'runtime_GPU_admission.json').is_file())
                if state.get('R01_source_freeze'):
                    revision=Path(state['R01_source_freeze']).parent
                    current_admission=revision/'runtime_GPU_admission.json'
                    snapshot['historical_GPU_admission_present']=snapshot['runtime_GPU_numerical_admission_passed']
                    snapshot['runtime_GPU_numerical_admission_passed']=current_admission.is_file() and json.loads(current_admission.read_text()).get('continuation_source_freeze_sha256')==hashlib.sha256((revision/'source_freeze.json').read_bytes()).hexdigest()
                    preparation=revision/'execution_admission.json'
                    snapshot['R01_execution_admission_passed']=preparation.is_file() and json.loads(preparation.read_text()).get('R01_source_freeze_sha256')==hashlib.sha256((revision/'source_freeze.json').read_bytes()).hexdigest()
                    snapshot['R01_approved']=json.loads((revision/'approval_record.json').read_text()).get('approved') is True
                    ledger=json.loads((loop/'data/native_budget_ledger.json').read_text())['records']
                    snapshot.setdefault('native_cost',{})['technical_recoveries']=sum(row['recovery']>0 for row in ledger)
                    snapshot['native_cost']['R01_extra_recoveries']=sum(row['recovery']==2 for row in ledger)
                    if state.get('status')=='waiting_for_R01_idle_GPU_20000MiB_60s':
                        preflight=revision/'gpu_preflight.json'
                        snapshot['physical_gpu']=json.loads(preflight.read_text()).get('chosen') if preflight.is_file() else None
                        snapshot['physical_gpu_is_pending_admission']=True

                gate=loop/'final_technical_QA_freeze.json'
                snapshot['final_technical_valid_count']=len(json.loads(gate.read_text())['valid_ids']) if gate.is_file() else None
                closeout = loop / 'delivery_F01/LOCAL_DELIVERY_VERIFICATION.json'
                if closeout.is_file() and not snapshot['coordinator_handle_live']:
                    delivery = json.loads(closeout.read_text())
                    if delivery['scientific_stage_completed'] and delivery['local_delivery_verified']:
                        snapshot['experiment_completed'] = True
                        snapshot['engineering_target_passed'] = delivery['engineering_target_passed']
                        snapshot['final_report'] = str(ROOT / 'docs/results/PRN_UE_LOOP_FIXED64_FINAL_REPORT_20261105.md')
                print(json.dumps(snapshot,indent=2));return 0
            result={'current_stage':'prn_ue_loop_20261103','status_source':'local_snapshot_not_live_PID_check',
                'previous_shared_corrector_completion_is_historical':True,
                'server_status_command':'ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"'}
            if (loop/'stage_status.json').is_file():result['cached_stage_status']=json.loads((loop/'stage_status.json').read_text(encoding='utf-8'))
            print(json.dumps(result,indent=2));return 0
        shared=ROOT/'experiments/shared_corrector_20261102'
        if (shared/'training_source_freeze.json').is_file():return shared_corrector_status(shared)
        broad=ROOT/'experiments/ue_generalization_20261101'
        if (broad/'protocol_freeze.json').is_file():
            completion=broad/'completion_status.json'
            if completion.is_file():
                # Completion metadata is published only after the finite run,
                # actual QA, full requirement audit and delivery are verified.
                # Keep the coordinator's original pending-audit terminal intact.
                data=json.loads(completion.read_text(encoding='utf-8'))
                report=ROOT/'docs/results/GENERALIZATION_FULL_BUDGET_FINAL_REPORT_20261101.md'
                out=broad/'run_20261101_072013_UTC'
                required=[(report,'report_sha256'),
                          (broad/'evidence/goal_completion_audit.json','goal_audit_sha256'),
                          (broad/'evidence/all_eight_requirements_review.json','all_eight_requirements_review_sha256'),
                          (out/'results_analysis.json','results_analysis_sha256'),
                          (out/'visual_review.json','visual_review_sha256')]
                for artifact,key in required:
                    if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest()!=data.get(key):
                        print('Missing or changed broad-camera completion evidence:',artifact);return 1
                audit=json.loads((broad/'evidence/goal_completion_audit.json').read_text(encoding='utf-8'))
                requirements=json.loads((broad/'evidence/all_eight_requirements_review.json').read_text(encoding='utf-8'))
                visual=json.loads((out/'visual_review.json').read_text(encoding='utf-8'))
                results=json.loads((out/'results_analysis.json').read_text(encoding='utf-8'))
                raw=json.loads((out/'status.json').read_text(encoding='utf-8'))
                if not (data.get('experiment_completed') is True and data.get('full_goal_completed') is True
                        and audit.get('full_goal_completed') is True
                        and requirements.get('all_eight_execution_and_reporting_requirements_complete') is True
                        and len(requirements.get('requirements',[]))==8
                        and all(item.get('status')=='proven_complete' for item in requirements['requirements'])
                        and visual.get('actual_visual_review_complete') is True
                        and raw.get('steps_completed')==2560 and raw.get('new_UE_frames')==372
                        and raw.get('branch')=='completed_full2560_and372_training_validation_and_independent16'
                        and results.get('independent_test_completed') is True):
                    print('Broad-camera completion is not proved by the required run/QA/audits.');return 1
                frozen=broad/'selected_png_freeze.json'
                chosen=json.loads(frozen.read_text(encoding='utf-8'))
                png=broad/'frozen/selected.png'
                if (hashlib.sha256(frozen.read_bytes()).hexdigest()!=data.get('selected_png_freeze_sha256')
                        or not png.is_file() or hashlib.sha256(png.read_bytes()).hexdigest()!=chosen['png_sha256']
                        or data.get('selected_png_sha256')!=chosen['png_sha256']):
                    print('Missing or changed broad-camera final PNG/freeze:',png);return 1
                # Target failure is a valid finite experimental outcome. Keep it
                # explicit and separate from execution/reporting completion.
                if data.get('engineering_target_met') != results['engineering_target']['engineering_target_met']:
                    print('Completion metadata differs from the actual engineering target outcome.');return 1
                print(json.dumps(data,indent=2));print(report)
                if os.name=='nt':print('Verified local completion snapshot; raw captures and full optimizer data remain on server.')
                return 0
            state=broad/'stage_status.json'
            data=json.loads(state.read_text(encoding='utf-8')) if state.is_file() else {'status':'broad_camera_protocol_frozen_before_execution'}
            summary={k:data[k] for k in ['status','pid','output','steps_completed','new_UE_frames','new_UE_budget_stage','child_pid','prn_updates','validation_residuals','test_residuals','test_RGB_reads','branch'] if k in data}
            if 'steps_completed' in summary:summary['steps_at_last_complete_checkpoint']=summary.pop('steps_completed')
            if 'new_UE_frames' in summary:summary['native_frames_in_completed_batches']=summary.pop('new_UE_frames')
            if data.get('error'):summary['error']=data['error'][-2500:]
            print(json.dumps(summary,indent=2))
            folders={}
            native_sources={**data.get('baseline_native_folders',{}),**data.get('native_folders',{})}
            for name,folder in native_sources.items():
                p=Path(folder)/'status.json'
                if p.is_file():
                    raw=json.loads(p.read_text(encoding='utf-8'));folders[name]={'status':raw['status'],'completed':len(raw.get('results',{})),'job':raw.get('job_label'),'UE_pid':raw.get('child_pid')}
            if folders:print(json.dumps({'native_live_snapshot':folders,'actual_completed_images':sum(v['completed'] for v in folders.values())},indent=2))
            out=Path(data['output']) if data.get('output') else None
            if out and out.is_dir():
                workers=[]
                for block in range(1,5):
                    p=out/('block_%d/status.json'%block)
                    if p.is_file():
                        v=json.loads(p.read_text(encoding='utf-8'));workers.append({k:v[k] for k in ['status','pid','physical_gpu','block','steps_completed_in_block','global_steps_completed','new_texture_gradients','codec_requests'] if k in v})
                if workers:print(json.dumps({'optimizer_blocks':workers,'actual_global_steps':max(w.get('global_steps_completed',0) for w in workers),'actual_codec_requests':sum(w.get('codec_requests',0) for w in workers)},indent=2))
            queue=broad/'optimization_preflight_queue/status.json'
            if queue.is_file():
                q=json.loads(queue.read_text(encoding='utf-8'));print(json.dumps({'setup_queue':'preflight','status':q['status'],'pid':q.get('pid'),'historical_phase_record':q['status'].startswith('completed')},indent=2))
            qa_queue=broad/'baseline_QA_queue/status.json'
            if qa_queue.is_file():
                q=json.loads(qa_queue.read_text(encoding='utf-8'));print(json.dumps({'setup_queue':'baseline_QA','status':q['status'],'pid':q.get('pid'),'historical_phase_record':q['status'].startswith('completed')},indent=2))
            if os.name=='nt':print('Local snapshot. Current server: ssh taco-train "cd /data/zhurunze/TACO_Reproduction && python3 project.py status"')
            return 0
        calibrated=ROOT/'experiments/ue_calibrated_20261031'
        if (calibrated/'completion_status.json').is_file():
            data=json.loads((calibrated/'completion_status.json').read_text(encoding='utf-8'))
            report=ROOT/'docs/results/UE_CALIBRATED_ROBUST_FULL_BUDGET_FINAL_REPORT_20261031.md'
            artifacts=[(report,data['report_sha256']),
                       (calibrated/'evidence/goal_completion_audit.json',data['goal_audit_sha256']),
                       (calibrated/'evidence/all_eight_requirements_review.json',data['all_eight_requirements_review_sha256'])]
            for path,digest in artifacts:
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                    print('Missing or changed calibrated-stage evidence:',path);return 1
            chosen=json.loads((calibrated/'selected_png_freeze.json').read_text(encoding='utf-8'))
            png=calibrated/'frozen/selected.png'
            if not png.is_file() or hashlib.sha256(png.read_bytes()).hexdigest()!=chosen['png_sha256']:
                print('Missing or changed calibrated-stage selected PNG:',png);return 1
            print(json.dumps(data,indent=2));print(report);return 0
        if (calibrated/'protocol_freeze.json').is_file():
            state=calibrated/'stage_status.json'
            if state.is_file():print(state.read_text(encoding='utf-8'))
            else:print('Active UE-feedback calibration stage: execution preparation; prior full-budget completion is historical.')
            return 0
        full=ROOT/'experiments/full_budget_20261031'
        if (full/'completion_status.json').is_file():
            data=json.loads((full/'completion_status.json').read_text(encoding='utf-8'));report=ROOT/'docs/results/FULL_BUDGET_ATTACK_TRANSFER_FINAL_REPORT_20261031.md';audit=full/'evidence/goal_completion_audit.json'
            for p,h in [(report,data['report_sha256']),(audit,data['goal_audit_sha256'])]:
                if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:print('Missing or changed full-budget evidence:',p);return 1
            print(json.dumps(data,indent=2));print(report);return 0
        if (full/'protocol_freeze.json').is_file():
            print('Active: one full-scene960-step attack, actual UE/Oodle forwards, fixed78UE budget; final6 only after PNG selection.')
            recovery=full/'contention_recovery_launch.json'
            if not recovery.is_file():recovery=full/'recovery_launch.json'
            if recovery.is_file():
                print('Dependency-repaired continuation (old coordinator failure retained as history):')
                print(recovery.read_text(encoding='utf-8'))
            for launchname,statefile in [('baseline_launch.json','coordinator_status.json'),('optimization_launch.json','supervisor_status.json'),('transfer_launch.json','status.json')]:
                p=full/launchname
                if not p.is_file():continue
                launch=json.loads(p.read_text(encoding='utf-8'));state=Path(launch['output'])/statefile
                print(launchname)
                if state.is_file():
                    if launchname=='optimization_launch.json' and recovery.is_file():
                        historic=json.loads(state.read_text(encoding='utf-8'));print('Historical original supervisor:',historic['status'],'; current transfer continuation follows below.')
                    else:print(state.read_text(encoding='utf-8'))
                    if launchname=='baseline_launch.json':
                        native=Path(launch['output'])/'status.json'
                        if native.is_file():
                            d=json.loads(native.read_text(encoding='utf-8'));print(json.dumps({'actual_completed_images':len(d.get('results',{})),'native_status':d['status'],'current_job':d.get('job_label'),'current_UE_pid':d.get('child_pid'),'gpu':d.get('gpu')},indent=2))
                    if launchname=='optimization_launch.json':
                        worker=Path(launch['output'])/'optimize/status.json'
                        if worker.is_file():
                            d=json.loads(worker.read_text(encoding='utf-8'));print(json.dumps({k:d[k] for k in ['status','pid','physical_gpu','gpu_uuid','steps_completed','view_gradients','actual_codec_requests','final6_images_read'] if k in d},indent=2))
                    if launchname=='transfer_launch.json':
                        d=json.loads(state.read_text(encoding='utf-8'));completed=12;current=[]
                        for name,folder in d.get('folders',{}).items():
                            p=Path(folder)/'status.json'
                            if not p.is_file():continue
                            n=json.loads(p.read_text(encoding='utf-8'));completed+=len(n.get('results',{}))
                            if n['status']!='completed_awaiting_quality_and_memory_review' and name not in d.get('partial_native_members',{}):current.append({'folder':name,'status':n['status'],'job':n.get('job_label'),'pid':n.get('child_pid'),'gpu':n.get('gpu')})
                        print(json.dumps({'actual_native_completed_including_initial12':completed,'fixed_native_total':78,'active_native_folders':current},indent=2))
                else:print(json.dumps(launch,indent=2)+'\nLocal snapshot: query server for current state.')
            return 0
        single=ROOT/'experiments/single_view_20261030'
        if (single/'completion_status.json').is_file():
            data=json.loads((single/'completion_status.json').read_text(encoding='utf-8'));report=ROOT/'docs/results/SINGLE_VIEW_PAIR_FINAL_REPORT_20261030.md';audit=single/'evidence/goal_completion_audit.json'
            for p,h in [(report,data['report_sha256']),(audit,data['goal_audit_sha256'])]:
                if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:print('Missing or changed completion evidence:',p);return 1
            print(json.dumps(data,indent=2));print(report);return 0
        if (single/'experiment_freeze.json').is_file():
            launchfile=single/'experiment_launch.json';print('Active: corresponding-only4-step single-view candidates vs frozen joint J;18UE; final6 sealed.')
            if launchfile.is_file():
                launch=json.loads(launchfile.read_text(encoding='utf-8'));state=Path(launch['output'])/'status.json'
                if state.is_file():
                    d=json.loads(state.read_text(encoding='utf-8'));print(json.dumps({k:d[k] for k in ['status','pid','new_UE_images','new_target_gradients','visual_folder','supported_targets'] if k in d},indent=2))
                else:print('Local snapshot; query server.\n'+launchfile.read_text(encoding='utf-8'))
            return 0
        allocation=ROOT/'experiments/view_allocation_20261030'
        if (allocation/'completion_status.json').is_file():
            data=json.loads((allocation/'completion_status.json').read_text(encoding='utf-8'))
            report=ROOT/'docs/results/VIEW_ALLOCATION_FINAL_REPORT_20261030.md';audit=allocation/'evidence/goal_completion_audit.json'
            for artifact,digest in [(report,data['report_sha256']),(audit,data['goal_audit_sha256'])]:
                if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest()!=digest:
                    print('Completion artifact missing or changed:',artifact);return 1
            print(json.dumps({k:data[k] for k in ['status','experiment_completed','balance_supported','qualifying_distant_views','strength_research_eligible_only_with_separate_protocol','new_vehicle_suppression_count','new_region_clearance_count','generalization_tested','automatic_expansion_allowed','final6_allowed','new_UE_images','pending_tasks']},indent=2));print(report);return 0
        if (allocation/'experiment_freeze.json').is_file() and not (allocation/'completion_status.json').is_file():
            print('Active stage: D cross-view allocation; bounded-scale vs original; final6 sealed.')
            launchfile=allocation/'experiment_launch.json'
            if launchfile.is_file():
                launch=json.loads(launchfile.read_text(encoding='utf-8'));state=Path(launch['output'])/'status.json'
                if state.is_file():
                    data=json.loads(state.read_text(encoding='utf-8'));print(json.dumps({k:data[k] for k in ['status','pid','new_UE_images','new_codec_requests','visual_folder','balance_supported'] if k in data},indent=2))
                else:print('Local snapshot; query server for live status.\n'+launchfile.read_text(encoding='utf-8'))
            return 0
        factorial=ROOT/'experiments/survival_anchor_20261030'
        if (factorial/'completion_status.json').is_file():
            data=json.loads((factorial/'completion_status.json').read_text(encoding='utf-8'))
            report=ROOT/'docs/results/SURVIVAL_ANCHOR_FACTORIAL_FINAL_REPORT_20261030.md'
            if not report.is_file() or hashlib.sha256(report.read_bytes()).hexdigest()!=data['report_sha256']:
                print('Completion report missing or changed:',report);return 1
            print(json.dumps({k:data[k] for k in ['status','experiment_completed','confirmed_real_detection_improvement','new_vehicle_suppression_count','new_all_class_clearance_count','generalization_tested','automatic_expansion_allowed','final6_allowed','ue_images','selected_confirmation_group']},indent=2))
            print(report);return 0
        if (factorial/'frozen/freeze.json').is_file() and not (factorial/'completion_status.json').is_file():
            print('Active stage: survival-loss x real-UE image anchoring factorial; final6 sealed.')
            print(factorial/'README.md')
            for name in ['experiment_launch.json','baseline_launch.json']:
                launchfile=factorial/name
                if launchfile.is_file():
                    launch=json.loads(launchfile.read_text(encoding='utf-8'));state=Path(launch['output'])/'status.json'
                    if state.is_file():
                        data=json.loads(state.read_text(encoding='utf-8'));print(json.dumps({k:data[k] for k in ['status','pid','job_label','gpu','new_UE_images','ue_frames_completed','ue_frames_reserved','visual_folder','visual_review_folder','chosen_group','selected_confirmation_group'] if k in data},indent=2));print('completed results:',len(data.get('results',{})))
                    else:print('Local launch snapshot; query server for current state.\n'+launchfile.read_text(encoding='utf-8'))
                    break
            return 0
        stage=ROOT/'experiments/ue_feedback_20261030'
        completed=stage/'completion_status.json'
        if completed.is_file():
            data=json.loads(completed.read_text(encoding='utf-8'))
            for key,digest in [('report','report_sha256'),('goal_audit','goal_audit_sha256')]:
                artifact=ROOT/data[key]
                if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest()!=data[digest]:
                    print('Completion artifact missing or changed:',artifact);return 1
            print(json.dumps({k:data[k] for k in ['status','experiment_completed','optimization_effective','real_relative_loss_drop_on_confirmation','new_vehicle_suppression_count','new_all_class_clearance_count','attack_transfer_validated','generalization_validated','final6_opened','ue_development_frames','pending_tasks']},indent=2))
            print(ROOT/data['report']);return 0
        if (stage/'protocol_freeze.json').is_file():
            print('Active stage: UE-feedback-assisted optimization; prior response failure retained; final6 gated.')
            print(stage/'README.md')
            active=stage/'feedback_active_launch.json'
            if active.exists():
                launch=json.loads(active.read_text(encoding='utf-8'));state=Path(launch['output'])/'status.json'
                if state.is_file():
                    data=json.loads(state.read_text(encoding='utf-8'))
                    print(json.dumps({k:data[k] for k in ['status','pid','ue_frames_completed','ue_frames_reserved','feedback_gradient_steps','control_gradient_steps','accepted_checkpoints','final6_images_read','visual_review_folder','qa_panel'] if k in data},indent=2))
                else:print('Local launch snapshot; inspect server project.py status for live files.\n'+active.read_text(encoding='utf-8'))
                return 0
            organizer=stage/'baseline_organizer_status_recovery1.json'
            if not organizer.exists():organizer=stage/'baseline_organizer_status.json'
            if organizer.exists():print(organizer.read_text(encoding='utf-8'))
            else:print('Inspect server baseline_launch.json and live PIDs; local navigation does not poll remote jobs.')
            return 0
        print('Stage complete: independent response gate REJECTED (2128 descent). No60-step attack; final6 unopened.')
        print(ROOT/'docs/results/SAMPLING_RESPONSE_STAGE_FINAL_REPORT_20261030.md');return 0
    if a.command=='locate':return locate(a.name)
    if a.command=='run':
        script=ALIASES.get(a.script,a.script).removesuffix('.py')
        if script not in plan()['active_modules']:parser.error('Not retained executable code; use locate/show for historical files.')
        args=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
        env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'code')+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        env['PYTHONDONTWRITEBYTECODE']='1'
        env['PYTHONUTF8']='1';env['PYTHONIOENCODING']='utf-8'
        return subprocess.call([sys.executable,str(ROOT/'code'/(script+'.py')),*args],cwd=ROOT,env=env)
    rows=[x for x in plan()['files'] if x['old']==a.original_path.replace('\\','/')]
    if len(rows)!=1:parser.error('Use the exact original path shown by locate.')
    row=rows[0];archive,separator,member=row['new'].partition('::')
    # Source snapshot also holds the original bytes of retained/edited code and notes.
    if not separator:archive=plan().get('source_archive','archive/legacy_source_20261030.zip');member=row['old']
    with zipfile.ZipFile(ROOT/archive) as z:
        if member not in z.namelist():parser.error('No archived copy; this resource was kept in place.')
        content=z.read(member)
    if hashlib.sha256(content).hexdigest()!=row['sha256']:parser.error('Archived bytes do not match original SHA256.')
    if a.command=='show':
        try:print(content.decode('utf-8-sig'))
        except UnicodeDecodeError:parser.error('Binary file; use extract with a new output path.')
        return 0
    output=a.output.resolve()
    if output.exists():parser.error('Output exists; refusing to overwrite.')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(content);print(output);return 0
if __name__=='__main__':raise SystemExit(main())
