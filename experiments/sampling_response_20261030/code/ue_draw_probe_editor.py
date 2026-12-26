"""Observe original native MRQ; do not change settings, assets, textures or passes."""
import os,sys,json,hashlib
from pathlib import Path
import unreal as u
B=Path('/data/zhurunze/ue-gray-migration')
request=json.loads(Path(os.environ['TACO_STREAMING_PROBE_REQUEST']).read_text())
out=Path(request['result_file']).parent;label=request['label']
sys.path.insert(0,str(B/'probe_inputs'));sys.path.insert(0,str(B/'attack_inputs'))
import probe_gray_streaming_editor as native
import replay_lit_attack_editor as replay
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(replay.__file__)==request['observation']['original_replay_sha256']
assert sha(native.__file__)==request['texture_replay']['approved_native_editor_sha256']
original_main=native.main;original_finished=native.finished
texture=None
def observed_main():
    global texture
    texture=u.load_asset(request['texture_replay']['transient_namespace']+'/T_Replay.T_Replay')
    assert texture is not None
    for slot,path in request['texture_replay']['materials'].items():
        actual=u.MaterialEditingLibrary.get_material_instance_texture_parameter_value(u.load_asset(path),'AddedColor')
        assert actual.get_path_name()==texture.get_path_name()
    before=json.loads(u.SamplingRuntimeProbeLibrary.inspect_texture_runtime(texture))
    assert before.get('success')
    (out/(label+'_pre_draw.json')).write_text(json.dumps(before,indent=2))
    u.SamplingRuntimeProbeLibrary.start_draw_trace(texture,str(out/(label+'_draw_trace.jsonl')))
    original_main()
def observed_finished(executor,success):
    try:
        u.SamplingRuntimeProbeLibrary.stop_draw_trace()
        after=json.loads(u.SamplingRuntimeProbeLibrary.inspect_texture_runtime(texture))
        (out/(label+'_post_draw.json')).write_text(json.dumps(after,indent=2))
    finally:original_finished(executor,success)
native.main=observed_main;native.finished=observed_finished
replay.main()
