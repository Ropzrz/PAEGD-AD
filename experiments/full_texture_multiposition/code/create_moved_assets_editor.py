"""Create isolated production-style sequences with explicit truck transforms."""
import hashlib
import json
import os
from pathlib import Path

import unreal as u


root = Path(os.environ['TACO_MULTIPOSITION_ROOT'])
stage = root / 'experiments/full_texture_multiposition'
plan = stage / 'moved_view_plan.json'
report = Path(os.environ['TACO_MULTIPOSITION_ASSETS'])
namespace = '/Game/TACOReplay/LitGrayNativeFullTextureMultiPosition01'
world = u.EditorLoadingAndSavingUtils.load_map('/Game/CityStreets/Maps/CityStreets')
info = json.loads((root / 'ue_transfer/ue_inventory.json').read_bytes())['controllers'][0]
actors = {actor.get_path_name(): actor for actor in u.GameplayStatics.get_all_actors_of_class(world, u.Actor)}
truck, camera = (actors[info[key]['path']] for key in ('truck', 'camera'))
mesh, = (c for c in truck.get_components_by_class(u.MeshComponent)
         if c.get_path_name() == info['mesh_components'][0]['path'])
tools = u.AssetToolsHelpers.get_asset_tools()
neutral = u.load_asset('/Game/TACOReplay/LitGrayNativeSubset_20261027_015744_699396_UTC/MI_Neutral_0.MI_Neutral_0')
gray = u.MaterialEditingLibrary.get_material_instance_texture_parameter_value(neutral, 'AddedColor')
assert gray


def constant(track, values):
    section = track.add_section()
    section.set_range(-200, 2)
    section.set_completion_mode(u.MovieSceneCompletionMode.RESTORE_STATE)
    channels = section.get_all_channels()
    assert len(channels) == len(values)
    for channel, value in zip(channels, values):
        channel.set_default(value)


def read_transform(binding):
    tracks = [track for track in binding.get_tracks() if isinstance(track, u.MovieScene3DTransformTrack)]
    track, = tracks
    section, = track.get_sections()
    return [float(channel.get_default()) for channel in section.get_all_channels()]


materials = {}
for slot in (0, 3):
    asset = tools.create_asset(f'MI_Neutral_{slot}', namespace, u.MaterialInstanceConstant,
                               u.MaterialInstanceConstantFactoryNew())
    u.MaterialEditingLibrary.set_material_instance_parent(asset, mesh.get_material(slot))
    u.MaterialEditingLibrary.set_material_instance_texture_parameter_value(asset, 'AddedColor', gray)
    assert u.EditorAssetLibrary.save_loaded_asset(asset)
    materials[slot] = asset

rotation = truck.get_actor_rotation()
scale = truck.get_actor_scale3d()
rows = []
for row in json.loads(plan.read_bytes())['rows']:
    name = 'LS_Gray_' + row['view_id']
    seq = tools.create_asset(name, namespace, u.LevelSequence, u.LevelSequenceFactoryNew())
    seq.set_display_rate(u.FrameRate(24, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(1)
    cb = seq.add_possessable(camera)
    pitch, yaw, roll = row['camera_rotation']
    expected_camera = [*row['camera_location_cm'], roll, pitch, yaw, 1., 1., 1.]
    constant(cb.add_track(u.MovieScene3DTransformTrack), expected_camera)
    component = seq.add_possessable(camera.get_component_by_class(u.CameraComponent))
    component.set_parent(cb)
    track = component.add_track(u.MovieSceneFloatTrack)
    track.set_property_name_and_path('FieldOfView', 'FieldOfView')
    constant(track, [row['camera_fov']])
    cut = seq.add_track(u.MovieSceneCameraCutTrack).add_section()
    cut.set_range(0, 1)
    binding_id = u.MovieSceneObjectBindingID()
    binding_id.set_editor_property('guid', cb.get_id())
    cut.set_camera_binding_id(binding_id)
    tb = seq.add_possessable(truck)
    expected_truck = [*row['truck_location_cm'], rotation.roll, rotation.pitch, rotation.yaw,
                      scale.x, scale.y, scale.z]
    constant(tb.add_track(u.MovieScene3DTransformTrack), expected_truck)
    mb = seq.add_possessable(mesh)
    mb.set_parent(tb)
    for slot, material in materials.items():
        track = mb.add_track(u.MovieScenePrimitiveMaterialTrack)
        slot_info = u.ComponentMaterialInfo()
        slot_info.set_editor_property('material_slot_index', slot)
        slot_info.set_editor_property('material_type', u.ComponentMaterialType.INDEXED_MATERIAL)
        track.set_material_info(slot_info)
        constant(track, [material])
    assert u.EditorAssetLibrary.save_loaded_asset(seq)
    actual_camera, actual_truck = read_transform(cb), read_transform(tb)
    for expected, actual in ((expected_camera, actual_camera), (expected_truck, actual_truck)):
        assert len(expected) == len(actual) and all(abs(a - b) < 1e-6 for a, b in zip(expected, actual))
    rows.append({**row, 'sequence': seq.get_path_name(),
                 'camera_channels': actual_camera, 'truck_channels': actual_truck})

with report.open('x', encoding='utf-8') as out:
    json.dump({'plan_sha256': hashlib.sha256(plan.read_bytes()).hexdigest(),
               'namespace': namespace, 'materials': {k: v.get_path_name() for k, v in materials.items()},
               'rows': rows, 'original_assets_saved': False}, out, indent=2)
