"""UE Python, final-PNG gated: save only new16 isolated test sequences/materials."""
from pathlib import Path
import hashlib,json
import unreal as u
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
design=load(B/'design_freeze.json');pool=load(B/'final24_pool_freeze.json')
assert design['final_pool_ids']==pool['ids'] and pool['RGB_reads']==0
ids=pool['ids'];destination=B/'prepared_assets_pool24.json';assert not destination.exists() and len(ids)==24
world=u.EditorLoadingAndSavingUtils.load_map('/Game/CityStreets/Maps/CityStreets');assert world
info=load(R/'ue_transfer/ue_inventory.json')['controllers'][0];actors={a.get_path_name():a for a in u.GameplayStatics.get_all_actors_of_class(world,u.Actor)}
truck,camera=[actors[info[k]['path']] for k in ('truck','camera')];mesh=next(c for c in truck.get_components_by_class(u.MeshComponent) if c.get_path_name()==info['mesh_components'][0]['path'])
parents={i:mesh.get_material(i) for i in [0,3]}
assert parents[0].get_path_name()=='/Game/VehicleVarietyPack/Materials/BoxTruck/M_BoxTruck_Body.M_BoxTruck_Body'
assert parents[3].get_path_name()=='/Game/VehicleVarietyPack/Materials/BoxTruck/M_BoxTruck_Box.M_BoxTruck_Box'
old=u.load_asset('/Game/TACOReplay/LitGrayNativeSubset_20261027_015744_699396_UTC/MI_Neutral_0.MI_Neutral_0');neutral=u.MaterialEditingLibrary.get_material_instance_texture_parameter_value(old,'AddedColor');assert neutral
namespace='/Game/TACOReplay/PRNUEInLoop_20261103_FinalPool24';tools=u.AssetToolsHelpers.get_asset_tools();instances={};newassets=[]
def constant(track,values):
 section=track.add_section();section.set_range(-200,2);section.set_completion_mode(u.MovieSceneCompletionMode.RESTORE_STATE);channels=list(section.get_all_channels());assert len(channels)==len(values)
 for c,v in zip(channels,values):c.set_default(v)
 return section
for i in [0,3]:
 asset=tools.create_asset('MI_Neutral_'+str(i),namespace,u.MaterialInstanceConstant,u.MaterialInstanceConstantFactoryNew());assert asset
 u.MaterialEditingLibrary.set_material_instance_parent(asset,parents[i]);u.MaterialEditingLibrary.set_material_instance_texture_parameter_value(asset,'AddedColor',neutral)
 assert u.MaterialEditingLibrary.get_material_instance_texture_parameter_value(asset,'AddedColor').get_path_name()==neutral.get_path_name()
 assert u.EditorAssetLibrary.save_loaded_asset(asset);instances[i]=asset;newassets.append(asset.get_path_name())
rows=[]
for sid in ids:
 meta=R/'MovieRenders'/sid/('LS_TruckRendering_'+sid+'.json');view=load(meta);sequence=tools.create_asset('LS_Gray_'+sid,namespace,u.LevelSequence,u.LevelSequenceFactoryNew());assert sequence
 sequence.set_display_rate(u.FrameRate(24,1));sequence.set_playback_start(0);sequence.set_playback_end(1);cb=sequence.add_possessable(camera);pitch,yaw,roll=view['camera_rotation'];constant(cb.add_track(u.MovieScene3DTransformTrack),[*view['camera_position'],roll,pitch,yaw,1.,1.,1.])
 component=sequence.add_possessable(camera.get_component_by_class(u.CameraComponent));component.set_parent(cb);track=component.add_track(u.MovieSceneFloatTrack);track.set_property_name_and_path('FieldOfView','FieldOfView');constant(track,[90.])
 cut=sequence.add_track(u.MovieSceneCameraCutTrack).add_section();cut.set_range(0,1);bid=u.MovieSceneObjectBindingID();bid.set_editor_property('guid',cb.get_id());cut.set_camera_binding_id(bid);tb=sequence.add_possessable(truck);mb=sequence.add_possessable(mesh);mb.set_parent(tb)
 for i in [0,3]:
  track=mb.add_track(u.MovieScenePrimitiveMaterialTrack);mi=u.ComponentMaterialInfo();mi.set_editor_property('material_slot_index',i);mi.set_editor_property('material_type',u.ComponentMaterialType.INDEXED_MATERIAL);track.set_material_info(mi);constant(track,[instances[i]])
 assert u.EditorAssetLibrary.save_loaded_asset(sequence);newassets.append(sequence.get_path_name());rows.append({'sample_id':sid,'sequence':sequence.get_path_name(),'metadata_sha256':sha(meta),'camera_position':view['camera_position'],'camera_rotation':view['camera_rotation'],'FOV':90.})
destination.write_text(json.dumps({'status':'prepared_isolated_PRN_UE_loop_pool24_assets','namespace':namespace,'views':rows,'new_assets_saved':newassets,'original_assets_saved':False,'design_freeze_sha256':sha(B/'design_freeze.json'),'pool_freeze_sha256':sha(B/'final24_pool_freeze.json'),'source_sha256':sha(__file__)},indent=2));u.log('TACO_PRN_UE_LOOP_POOL24_ASSETS_PREPARED')
