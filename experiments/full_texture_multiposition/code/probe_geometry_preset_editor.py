"""Inspect the original MatrixCity depth/mask presets and truck stencil."""
import json
import os
from pathlib import Path

import unreal as u


root = Path(os.environ['TACO_MULTIPOSITION_ROOT'])
out = Path(os.environ['TACO_MULTIPOSITION_GEOMETRY_PRESET'])
world = u.EditorLoadingAndSavingUtils.load_map('/Game/CityStreets/Maps/CityStreets')
info = json.loads((root / 'ue_transfer/ue_inventory.json').read_bytes())['controllers'][0]
actors = {a.get_path_name(): a for a in u.GameplayStatics.get_all_actors_of_class(world, u.Actor)}
truck = actors[info['truck']['path']]
mesh, = (c for c in truck.get_components_by_class(u.MeshComponent)
         if c.get_path_name() == info['mesh_components'][0]['path'])
presets = {}
for name in ('RenderConfig', 'Pending_MoviePipelinePrimaryConfig'):
    asset = u.load_asset('/Game/' + name)
    assert asset
    writer = asset.find_setting_by_class(u.CustomMoviePipelineOutput)
    deferred = asset.find_setting_by_class(u.CustomMoviePipelineDeferredPass)
    assert writer and deferred
    passes = []
    for row in writer.get_editor_property('additional_render_passes'):
        passes.append({key: str(row.get_editor_property(key))
                       for key in ('enabled', 'render_pass_name', 'material', 'extension')})
    output = asset.find_setting_by_class(u.MoviePipelineOutputSetting)
    resolution = output.get_editor_property('output_resolution')
    presets[name] = {'settings': [setting.get_class().get_name() for setting in asset.get_all_settings()],
                     'resolution': [resolution.x, resolution.y],
                     'filename': str(output.get_editor_property('file_name_format')),
                     'rgb_enabled': bool(writer.get_editor_property('enable_render_pass_rgb')),
                     'passes': passes}
result = {
    'presets': presets,
    'truck_stencil': {key: mesh.get_editor_property(key)
                      for key in ('render_custom_depth', 'custom_depth_stencil_value')},
    'scope': 'Read-only preset and scene inspection. No images.',
}
with out.open('x', encoding='utf-8') as file:
    json.dump(result, file, indent=2)
