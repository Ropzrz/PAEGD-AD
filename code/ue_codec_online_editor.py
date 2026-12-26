"""Bounded isolated UE codec IPC worker; no original assets edited or saved."""
import os,json,hashlib,time
from pathlib import Path
import unreal as u
session=Path(os.environ['TACO_CODEC_ONLINE_SESSION']);config=json.loads((session/'session.json').read_text());cache={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
write(session/'ready.json',{'status':'ready_actual_ue_codec_worker','pid':os.getpid(),'max_requests':config['max_requests']})
for number in range(config['max_requests']):
    req=session/'requests'/f'{number:06d}.json';started=time.monotonic()
    while not req.exists():
        if time.monotonic()-started>600:raise TimeoutError('Bounded codec worker received no next request within ten minutes')
        time.sleep(.05)
    request=json.loads(req.read_text());png=Path(request['png']);h=sha(png);assert h==request['png_sha256']
    cached=h in cache
    if not cached:
        task=u.AssetImportTask();namespace='/Game/TACOCodecOnline_'+session.name+'/'+h
        for key,value in dict(filename=str(png),destination_path=namespace,destination_name='T_Online',automated=True,save=False,replace_existing=False).items():task.set_editor_property(key,value)
        u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task]);texture=u.load_asset(namespace+'/T_Online.T_Online');assert texture
        properties={'srgb':True,'address_x':u.TextureAddress.TA_WRAP,'address_y':u.TextureAddress.TA_WRAP,'compression_settings':u.TextureCompressionSettings.TC_DEFAULT,
            'mip_gen_settings':u.TextureMipGenSettings.TMGS_FROM_TEXTURE_GROUP,'lod_group':u.TextureGroup.TEXTUREGROUP_WORLD,'lod_bias':0,'filter':u.TextureFilter.TF_DEFAULT,'virtual_texture_streaming':False,'defer_compression':False}
        for key,value in properties.items():texture.set_editor_property(key,value);assert texture.get_editor_property(key)==value
        result=json.loads(u.CodecProbeLibrary.export_encoded_mips(texture,str(session/'payloads'/h)))
        assert result.get('success') and result['pixel_format']=='PF_DXT1',result
        assert result['encoder']=='UE5 Oodle Texture' and result['oodle_rdo']==0 and result['encode_metadata_valid']
        cache[h]=result
    result=cache[h];top=result['mips'][0];assert top['width']==top['height']==512 and top['bytes']==131072
    write(session/'responses'/f'{number:06d}.json',{'status':'encoded_actual_ue_platform_mips','request_id':number,'png_sha256':h,
        'request_sha256':sha(req),'metadata':result,'top_mip_sha256':sha(top['file']),'cache_hit':cached,'assets_saved':False})
write(session/'worker_completed.json',{'status':'completed_bounded_codec_requests','requests':config['max_requests'],'unique_pngs':len(cache),'assets_saved':False})
