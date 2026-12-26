"""Produce an isolated, single-sample UV EXR using the production sequence.

Run inside UnrealEditor-Cmd. The auxiliary pass changes only in-memory parent
bindings on the two isolated replay instances and its own MRQ config. Render
receipts must be admitted by RGB alignment and UV/probe QA before optimization.
"""

from pathlib import Path
import hashlib
import json
import os

import unreal as u


TAG = {'0': 3.125, '3': 6.25}
STATE = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(status, **fields):
    path = Path(STATE['request']['receipt'])
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'status': status, **fields}, indent=2))
    temp.replace(path)


def added_color_coordinates(parent):
    """Require the observed default channel-0 path. Fail on a graph mismatch."""
    editor = u.MaterialEditingLibrary
    nodes = [editor.get_material_property_input_node(parent, u.MaterialProperty.MP_BASE_COLOR)]
    seen = set()
    matches = []
    while nodes:
        node = nodes.pop()
        if node is None or node.get_path_name() in seen:
            continue
        seen.add(node.get_path_name())
        inputs = [item for item in editor.get_inputs_for_material_expression(parent, node) if item]
        if isinstance(node, u.MaterialExpressionTextureSampleParameter2D):
            if str(node.get_editor_property('parameter_name')) == 'AddedColor':
                matches.append((node, inputs))
        nodes.extend(inputs)
    if len(matches) != 1:
        raise ValueError(f'Expected one AddedColor node on {parent.get_path_name()}')
    node, connected = matches[0]
    channel = int(node.get_editor_property('const_coordinate'))
    if channel != 0 or connected:
        raise ValueError('AddedColor UV input is not the supported default UV0')
    return {'expression': node.get_path_name(), 'uv_channel': channel, 'input_nodes': []}


def bind_uv_materials(request):
    editor = u.MaterialEditingLibrary
    tools = u.AssetToolsHelpers.get_asset_tools()
    bindings = []
    assert set(request['materials']) == set(TAG)
    for slot, path in request['materials'].items():
        if not path.startswith('/Game/TACOReplay/') or not path.endswith(f'/MI_Neutral_{slot}.MI_Neutral_{slot}'):
            raise ValueError(f'Expected an isolated replay instance: {path}')
        instance = u.load_asset(path)
        parent = instance.get_editor_property('parent')
        if not isinstance(parent, u.Material):
            raise ValueError('Expected direct approved Body or Box material parent')
        graph = added_color_coordinates(parent)
        material = tools.create_asset(f'M_VisibleUV_{slot}', request['namespace'], u.Material,
                                      u.MaterialFactoryNew())
        material.set_editor_property('shading_model', u.MaterialShadingModel.MSM_UNLIT)
        material.set_editor_property('two_sided', parent.get_editor_property('two_sided'))
        coord = editor.create_material_expression(material, u.MaterialExpressionTextureCoordinate)
        coord.set_editor_property('coordinate_index', graph['uv_channel'])
        code = editor.create_material_expression(material, u.MaterialExpressionCustom)
        inp = u.CustomInput()
        inp.set_editor_property('input_name', 'UV')
        code.set_editor_property('inputs', [inp])
        code.set_editor_property('output_type', u.CustomMaterialOutputType.CMOT_FLOAT3)
        code.set_editor_property('code', f'return pow(float3(frac(UV) * 0.75 + 0.125, {TAG[slot]}), 2.2) / 0.18;')
        assert editor.connect_material_expressions(coord, '', code, 'UV')
        assert editor.connect_material_property(code, '', u.MaterialProperty.MP_EMISSIVE_COLOR)
        editor.recompile_material(material)
        editor.set_material_instance_parent(instance, material)
        assert instance.get_editor_property('parent') == material
        bindings.append({'slot': int(slot), 'instance': path, 'parent': parent.get_path_name(),
                         'aux_parent': material.get_path_name(), 'blue_tag': TAG[slot], **graph})
    return bindings


def configure_aux(request):
    queue = u.MoviePipelineLibrary.load_manifest_file_from_string(request['manifest'])
    if queue is None:
        raise ValueError(f'UE could not load the staged queue: {request["manifest"]}')
    job, = queue.get_jobs()
    config = job.get_configuration()
    config.initialize_transient_settings()
    output = config.find_setting_by_class(u.MoviePipelineOutputSetting)
    size = output.get_editor_property('output_resolution')
    assert (size.x, size.y) == (1920, 1080)
    output.set_editor_property('output_directory', u.DirectoryPath(request['output_dir']))
    output.set_editor_property('file_name_format', 'visible_uv.{frame_number}')
    output.set_editor_property('override_existing_output', False)
    png = config.find_setting_by_class(u.MoviePipelineImageSequenceOutput_PNG)
    assert png is not None
    config.remove_setting(png)
    exr = config.find_or_add_setting_by_class(u.MoviePipelineImageSequenceOutput_EXR)
    exr.set_editor_property('multilayer', False)
    color = config.find_or_add_setting_by_class(u.MoviePipelineColorSetting)
    color.set_editor_property('disable_tone_curve', True)
    aa = config.find_or_add_setting_by_class(u.MoviePipelineAntiAliasingSetting)
    aa.set_editor_property('spatial_sample_count', 1)
    aa.set_editor_property('temporal_sample_count', 1)
    aa.set_editor_property('override_anti_aliasing', True)
    aa.set_editor_property('anti_aliasing_method', u.AntiAliasingMethod.AAM_NONE)
    game = config.find_setting_by_class(u.MoviePipelineGameOverrideSetting)
    game.set_editor_property('texture_streaming', u.MoviePipelineTextureStreamingMethod.NONE)
    # UE 5.5.4 minimal post processing uses gamma-only with fixed exposure.
    variables = config.find_or_add_setting_by_class(u.MoviePipelineConsoleVariableSetting)
    for name, value in request['cvars'].items():
        if not variables.add_or_update_console_variable(name, value):
            raise ValueError(f'Could not set auxiliary CVar {name}')
    return queue


def finished(executor, success):
    try:
        files = sorted(Path(STATE['request']['output_dir']).rglob('*.exr'))
        valid = bool(success) and len(files) == 1 and not STATE['errors']
        record('captured_aux_pending_alignment_QA' if valid else 'aux_capture_failed',
               outputs=[{'file': str(p), 'sha256': sha(p)} for p in files],
               bindings=STATE['bindings'], errors=STATE['errors'])
    finally:
        u.EditorPythonScripting.set_keep_python_script_alive(False)


def error(executor, pipeline, fatal, message):
    if fatal:
        STATE['errors'].append(str(message))


def main():
    request_file = Path(os.environ['TACO_SURFACE_AUX_REQUEST'])
    request = json.loads(request_file.read_text())
    STATE.update(request=request, errors=[])
    assert sha(request['manifest']) == request['manifest_sha256']
    assert request['namespace'].startswith('/Game/TACOReplay/SurfaceAux_')
    try:
        STATE['bindings'] = bind_uv_materials(request)
        STATE['queue'] = configure_aux(request)
        if request['mode'] == 'nullrhi_preflight':
            record('aux_graph_and_queue_preflight_passed', bindings=STATE['bindings'], new_outputs=0)
            return
        assert request['mode'] == 'capture'
        executor = u.MoviePipelinePIEExecutor()
        executor.set_is_rendering_offscreen(True)
        STATE['executor'] = executor
        executor.on_executor_errored_delegate.add_callable_unique(error)
        executor.on_executor_finished_delegate.add_callable_unique(finished)
        u.EditorPythonScripting.set_keep_python_script_alive(True)
        record('aux_capture_starting', bindings=STATE['bindings'])
        executor.execute(STATE['queue'])
    except Exception as exc:
        record('aux_editor_failed', error=repr(exc), bindings=STATE.get('bindings', []))
        u.EditorPythonScripting.set_keep_python_script_alive(False)
        raise


main()
