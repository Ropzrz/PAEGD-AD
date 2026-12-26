"""Read production-project Vulkan material/sampler metadata; no MRQ or asset save."""
import os,json,hashlib
from pathlib import Path
import unreal as u
O=Path(os.environ['TACO_SAMPLING_METADATA_OUT'])
F=Path('/data/zhurunze/ue-gray-migration/coarse_delta_control/20261029_104944_120544_UTC')
plan=json.loads((F/'plan.json').read_text());ident=json.loads((F/'control_identity.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
report={'status':'collecting_runtime_material_metadata','engine':u.SystemLibrary.get_engine_version(),
    'source_sha256':sha(__file__),'native_plan_sha256':sha(F/'plan.json'),'new_mrq_frames':0,'assets_saved':False,
    'runtime_cvars':{},'materials':[],'textures':[],
    'actual_per_fragment_mip_selection_measured':False,'runtime_mip_residency_measured':False,
    'limits':'Production project with actual Vulkan context, mapEntry; material graph and active process CVars only. No rendered vehicle draw or per-view mip bias observed here. Texture residency APIs may be unavailable to Python; do not infer actual sampled LOD from mip count/export.'}
def persist():
    tmp=O/'metadata.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(O/'metadata.json')
def prop(obj,name):
    try:
        v=obj.get_editor_property(name)
        return v if isinstance(v,(bool,int,float,str)) else str(v)
    except Exception as e:return {'unavailable':str(e)[:180]}
for key in ['r.MaxAnisotropy','r.MipMapLODBias','r.Streaming.MipBias','r.Streaming.UseAllMips','r.ScreenPercentage','r.TemporalAA.Upsampling','r.AntiAliasingMethod','r.ViewTextureMipBias.Min','r.ViewTextureMipBias.Offset']:
    try:report['runtime_cvars'][key]=u.SystemLibrary.get_console_variable_float_value(key)
    except Exception as e:report['runtime_cvars'][key]={'unavailable':repr(e)}
persist()
for slot,path in plan['jobs'][0]['texture_replay']['materials'].items():
    original=u.load_asset(path);assert original
    item={'slot':slot,'instance':path,'parent_chain':[],'texture_samples':[],'graph_errors':[]};material=original
    for _ in range(12):
        item['parent_chain'].append(material.get_path_name())
        if isinstance(material,u.Material):break
        material=material.get_editor_property('parent');assert material
    assert isinstance(material,u.Material)
    seen=set();queue=[]
    for name in ['MP_BASE_COLOR','MP_EMISSIVE_COLOR','MP_MATERIAL_ATTRIBUTES']:
        try:
            node=u.MaterialEditingLibrary.get_material_property_input_node(material,getattr(u.MaterialProperty,name))
            if node:queue.append(node)
        except Exception as e:item['graph_errors'].append({'property':name,'error':repr(e)[:250]})
    while queue:
        node=queue.pop()
        if node is None:continue
        name=node.get_path_name()
        if name in seen:continue
        seen.add(name)
        if isinstance(node,u.MaterialExpressionTextureSample):
            item['texture_samples'].append({'expression':name,'class':node.get_class().get_name(),
                **{key:prop(node,key) for key in ['parameter_name','sampler_source','sampler_type','mip_value_mode','automatic_view_mip_bias','const_coordinate','texture']}})
        try:queue.extend(x for x in u.MaterialEditingLibrary.get_inputs_for_material_expression(material,node) if x is not None)
        except Exception as e:item['graph_errors'].append({'expression':name,'error':repr(e)[:250]})
    item['reachable_expression_count']=len(seen)
    # Text export gives independent node/property evidence if graph helpers are partial.
    try:
        task=u.AssetExportTask();task.object=material;task.filename=str(O/('slot'+slot+'_material.t3d'));task.automated=True;task.prompt=False;task.selected=False
        task.exporter=u.MaterialExporterT3D();item['text_export_success']=bool(u.Exporter.run_asset_export_task(task))
    except Exception as e:item['text_export_error']=repr(e)[:300]
    report['materials'].append(item);persist()
task=u.AssetImportTask()
for k,v in dict(filename=ident['textures']['anchor']['png'],destination_path='/Game/SamplingReadOnlyProbe_'+O.name,destination_name='T_ActualAnchor',automated=True,save=False,replace_existing=False).items():task.set_editor_property(k,v)
u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
texture=u.load_asset('/Game/SamplingReadOnlyProbe_'+O.name+'/T_ActualAnchor.T_ActualAnchor');assert texture
settings={'srgb':True,'address_x':u.TextureAddress.TA_WRAP,'address_y':u.TextureAddress.TA_WRAP,'compression_settings':u.TextureCompressionSettings.TC_DEFAULT,
    'mip_gen_settings':u.TextureMipGenSettings.TMGS_FROM_TEXTURE_GROUP,'lod_group':u.TextureGroup.TEXTUREGROUP_WORLD,'lod_bias':0,'filter':u.TextureFilter.TF_DEFAULT,'virtual_texture_streaming':False,'defer_compression':False}
for k,v in settings.items():texture.set_editor_property(k,v);assert texture.get_editor_property(k)==v
row={'path':texture.get_path_name(),'source_png_sha256':sha(ident['textures']['anchor']['png']),'properties':{k:prop(texture,k) for k in settings},'query_results':{}}
for name in ['get_num_mips','get_num_resident_mips','get_num_requested_mips','blueprint_get_size_x','blueprint_get_size_y']:
    try:row['query_results'][name]=getattr(texture,name)()
    except Exception as e:row['query_results'][name]={'unavailable':repr(e)[:200]}
assert hasattr(u,'SamplingRuntimeProbeLibrary'),'Read-only runtime plugin class unavailable; do not infer missing RHI data'
cpp=json.loads(u.SamplingRuntimeProbeLibrary.inspect_texture_runtime(texture))
assert cpp.get('success') and cpp['rhi_texture_valid'],cpp
row['runtime_cpp']=cpp
report['textures'].append(row)
report['runtime_mip_residency_measured']=True
report['sampler_reconstruction_rhi_identity_matched']=cpp['sampler_matches_reconstructed_rhi_object']
assert all(sha(p)==h for p,h in plan['protected_asset_sha256'].items())
report.update(status='completed_runtime_metadata_with_explicit_missing_fields',protected_assets_unchanged=True)
persist();u.log('SAMPLING_RUNTIME_METADATA_COMPLETED')
