"""Differentiable actual-coded a78 + one frozen shared corrector, no UE image anchors."""
from pathlib import Path
import functools,hashlib,json,sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sys.path.insert(0,str(R/'code'))
from prn_texture_preserve import load_checkpoint
from uv_sampling import sample_repeat_uv
from editable_regions import restricted_input,compose_editable
from attack_lit_gray_texture import letterbox_tensor
from ue_codec_client import decode_bc1
from shared_residual import SharedResidual
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def quantize_ste(t):
    t=t.clamp(0,1)
    return t+((t*255).round()/255-t).detach()

class SharedAttackProxy:
    def __init__(self,selected_corrector,ids,device='cuda:0',test_context_manifest=None):
        self.device=device;self.ids=tuple(ids);self.bindings={};self.levels={}
        def bound(p):self.bindings[str(p)]=sha(p);return load(p)
        selection=bound(selected_corrector);chosen=selection['selected'];assert sha(chosen['checkpoint'])==chosen['checkpoint_sha256'];self.bindings[chosen['checkpoint']]=chosen['checkpoint_sha256']
        self.corrector=SharedResidual().to(device);payload=torch.load(chosen['checkpoint'],map_location=device,weights_only=True);self.corrector.load_state_dict(payload['model']);self.corrector.eval().requires_grad_(False)
        PRN=R/'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt';assert sha(PRN)=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea';self.bindings[str(PRN)]=sha(PRN);self.prn=load_checkpoint(PRN,device).eval().requires_grad_(False)
        self.before_prn={k:v.cpu().clone() for k,v in self.prn.state_dict().items()};self.before_corrector={k:v.cpu().clone() for k,v in self.corrector.state_dict().items()}
        self.cache=bound(B/'input_cache_20261102_023042_UTC/manifest.json');source=bound(B/'data/source_review_and_split.json');quality=bound(B/'training_quality_admission.json')
        assert not set(self.ids)&set(quality['technical_quarantine_ids'])
        tests=set(load(B/'new_test_ids_freeze.json')['ids'])
        is_test=bool(set(self.ids)&tests)
        if is_test:
            assert set(self.ids)<=tests and test_context_manifest is not None
            # No novel RGB/depth/gray/context file is read until all public
            # method/texture/correspondence gates have been verified.
            from shared_official_metrics import allow_view
            for sid in self.ids:allow_view(sid)
            frozen=bound(B/'selected_texture_freeze.json')
            assert frozen['corrector_selection_sha256']==sha(selected_corrector)
            test_context=bound(test_context_manifest)
            assert test_context['method_final_png_freeze_sha256']==sha(B/'selected_texture_freeze.json')
            assert test_context['all16_geometry_valid'] and set(test_context['rows'])==tests
        else:
            assert test_context_manifest is None and set(self.ids)<=set(self.cache['cameras'])
        self.rows={}
        for rows in source['groups'].values():
            for row in rows:
                sid=row['sample_id']
                if sid not in self.ids:continue
                if sid in self.levels:assert self.levels[sid]==row['resident_level']
                self.levels[sid]=row['resident_level'];self.rows[sid]=row
        if is_test:
            for sid in self.ids:
                row=test_context['rows'][sid]
                assert row['geometry_iou']>=.9
                self.cache['cameras'][sid]={'file':row['camera_cache'],'sha256':row['camera_cache_sha256'],
                                          'geometry':row['geometry'],'geometry_sha256':row['geometry_sha256']}
                self.rows[sid]={'inputs':row['inputs']};self.levels[sid]=row['resident_level']
        assert set(self.rows)==set(self.ids)
        # Bind approved geometry and spatial sources, not native attack target images.
        for sid in self.ids:
            cam=self.cache['cameras'][sid]
            for key in ['file','geometry']:
                digest=cam['sha256' if key=='file' else 'geometry_sha256']
                assert sha(cam[key])==digest;self.bindings[cam[key]]=digest
            for item in self.rows[sid]['inputs'].values():assert sha(item['path'])==item['sha256'];self.bindings[item['path']]=item['sha256']

    @functools.lru_cache(maxsize=8)
    def camera(self,sid):
        assert sid in self.ids
        cam=self.cache['cameras'][sid];geometry=torch.load(cam['geometry'],map_location='cpu',weights_only=True);static=torch.load(cam['file'],map_location='cpu',weights_only=True)
        def rgb(path):
            with Image.open(path) as im:a=np.array(im.convert('RGB'),copy=True)
            return torch.from_numpy(a.transpose(2,0,1).copy())[None].float()/255
        inp=self.rows[sid]['inputs'];ref=rgb(inp['reference']['path']);gray=rgb(inp['gray']['path'])
        with Image.open(inp['depth']['path']) as im:depth=torch.from_numpy(np.array(im.convert('L'),copy=True))[None,None].float()/255
        return geometry,static,ref,gray,depth

    def scene(self,sid,coded):
        """Actual mip values in forward; caller attaches the declared texture STE."""
        c,s,ref,gray,depth=self.camera(sid);c={k:v.to(self.device) for k,v in c.items()};ref=ref.to(self.device);gray=gray.to(self.device);depth=depth.to(self.device)
        raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];rendered=restricted_input(raw,ref,c['region'],c['alpha'])
        full=compose_editable(self.prn(rendered,gray,depth),ref,c['region']);base=letterbox_tensor(quantize_ste(full),640)
        mask=s['editable'].to(self.device);scale=torch.full_like(mask,self.levels[sid]/9.)
        predicted=self.corrector(letterbox_tensor(rendered,640),base,s['gray'].to(self.device),s['depth'].to(self.device),mask,scale)
        fixed=(mask==0).expand_as(predicted);assert torch.equal(predicted.detach()[fixed],base.detach()[fixed])
        # The module lives at640; deploy its additive residual in the original
        # image, then enforce the full-resolution material mask before RGB8.
        # This preserves fixed parts and makes formal PNG/letterbox evaluation
        # match the attack's deployed numerical forward (no full-frame upscale).
        delta=F.interpolate((predicted-base)[:,:,140:500,:],size=(1080,1920),mode='bilinear',align_corners=False)
        baseline_full=quantize_ste(full)
        deployed=quantize_ste((baseline_full+c['region']*delta).clamp(0,1))
        fixed_full=(c['region']==0).expand_as(deployed)
        assert torch.equal(deployed.detach()[fixed_full],baseline_full.detach()[fixed_full])
        return {'corrected640':letterbox_tensor(deployed,640),'corrected_full':deployed,
                'direct_module640':predicted,'a78_640':base,'a78_full':baseline_full,
                'editable640':mask,'resident_level':self.levels[sid]}

    def chain(self,entry_path):
        e=load(entry_path);assert sha(e['png'])==e['png_sha256'];assert sha(e['response'])==e['response_sha256'];meta=load(e['response'])['metadata'];assert meta['encoder']=='UE5 Oodle Texture' and meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['oodle_effort']==20 and meta['oodle_rdo']==0
        out={}
        for level in set(self.levels.values()):
            row=e['mips'][level];assert sha(row['file'])==row['sha256'];out[level]=decode_bc1(Path(row['file']).read_bytes(),row['width'],row['height']).to(self.device)
        return out

    def unchanged(self):
        assert all(torch.equal(self.before_prn[k],v.cpu()) for k,v in self.prn.state_dict().items())
        assert all(torch.equal(self.before_corrector[k],v.cpu()) for k,v in self.corrector.state_dict().items())
        assert all(sha(p)==h for p,h in self.bindings.items())
