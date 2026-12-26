"""Render legacy-format depth and stencil mask in the moved UE sequence."""
import hashlib
import json
import os
from pathlib import Path

import unreal as u


request = json.loads(Path(os.environ['TACO_SURFACE_AUX_REQUEST']).read_bytes())
manifest = Path(request['manifest'])
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == request['manifest_sha256']
queue = u.MoviePipelineLibrary.load_manifest_file_from_string(str(manifest))
job, = queue.get_jobs()
config = job.get_configuration()
config.initialize_transient_settings()
output = config.find_setting_by_class(u.MoviePipelineOutputSetting)
size = output.get_editor_property('output_resolution')
assert (size.x, size.y) == (1920, 1080)
output.set_editor_property('output_directory', u.DirectoryPath(request['output_dir']))
output.set_editor_property('file_name_format', '{render_pass}.{frame_number}')
output.set_editor_property('override_existing_output', False)

preset = u.load_asset('/Game/Pending_MoviePipelinePrimaryConfig')
original = preset.find_setting_by_class(u.CustomMoviePipelineOutput)
passes = [row for row in original.get_editor_property('additional_render_passes')
          if row.get_editor_property('render_pass_name') in ('Depth', 'Mask')]
expected = {
    'Depth': '/MatrixCityPlugin/Materials/PPM_DepthMap_Parent.PPM_DepthMap_Parent',
    'Mask': '/Game/Material/Mask.Mask',
}
for row in passes:
    name = row.get_editor_property('render_pass_name')
    assert row.get_editor_property('enabled')
    assert row.get_editor_property('material').get_path_name() == expected[name]
    assert row.get_editor_property('extension') == u.CustomImageFormat.JPEG
assert len(passes) == 2
if kind := request.get('probe_channel'):
    assert kind in expected
    passes = [row for row in passes if row.get_editor_property('render_pass_name') == kind]
    expected = {kind: expected[kind]}

deferred = config.find_setting_by_class(u.MoviePipelineDeferredPassBase)
png = config.find_setting_by_class(u.MoviePipelineImageSequenceOutput_PNG)
assert deferred and png
config.remove_setting(deferred)
config.remove_setting(png)
assert config.find_or_add_setting_by_class(u.CustomMoviePipelineDeferredPass)
writer = config.find_or_add_setting_by_class(u.CustomMoviePipelineOutput)
writer.set_editor_property('enable_render_pass_rgb', False)
writer.set_editor_property('additional_render_passes', passes)

variables = config.find_or_add_setting_by_class(u.MoviePipelineConsoleVariableSetting)
for name, value in request['probe_cvars'].items():
    assert variables.add_or_update_console_variable(name, value), name
aa = config.find_setting_by_class(u.MoviePipelineAntiAliasingSetting)
if aa:
    aa.set_editor_property('spatial_sample_count', 1)
    aa.set_editor_property('temporal_sample_count', 1)

receipt = Path(request['receipt'])
errors = []


def record(status, **values):
    temp = receipt.with_suffix('.tmp')
    temp.write_text(json.dumps({'status': status, 'sample_id': request['sample_id'],
                               'materials': expected, **values}, indent=2))
    temp.replace(receipt)


def failed(executor, pipeline, fatal, reason):
    errors.append({'fatal': bool(fatal), 'reason': str(reason)})


def finished(executor, success):
    files = sorted(Path(request['output_dir']).rglob('*.jpeg'))
    try:
        paths = {kind: [p for p in files if p.name.startswith(kind + '.')] for kind in expected}
        valid = bool(success) and not errors and len(files) == len(expected) and all(len(p) == 1 for p in paths.values())
        record('geometry_capture_pending_QA' if valid else 'geometry_capture_failed', errors=errors,
               files=[{'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files])
    finally:
        u.EditorPythonScripting.set_keep_python_script_alive(False)


if request['mode'] == 'nullrhi_preflight':
    record('geometry_graph_and_queue_preflight_passed', sequence=str(job.sequence), new_outputs=0)
else:
    assert request['mode'] == 'capture'
    executor = u.MoviePipelinePIEExecutor()
    executor.set_is_rendering_offscreen(True)
    executor.on_executor_errored_delegate.add_callable_unique(failed)
    executor.on_executor_finished_delegate.add_callable_unique(finished)
    u.EditorPythonScripting.set_keep_python_script_alive(True)
    executor.execute(queue)
