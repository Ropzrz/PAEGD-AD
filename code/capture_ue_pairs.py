"""RETIRED: this batch entry point is disabled after an actual UE crash.

Use ue_single_view.py and separate native HighResShot commands instead.
The original controller remains below only for incident analysis/tests.

UE 5.5 editor paired screenshots, using original material AddedColor inputs.

Run in UE Cmd: py "E:/TACO_Reproduction/capture_ue_pairs.py"
New imported textures are saved separately; level and existing assets are not
saved. Temporary material/camera changes are restored on completion/error.
This is a viewport transfer preflight, not a replacement for matched MRQ tests.
"""
import hashlib
import json
import math
import struct
import time
from datetime import datetime, timezone
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def png_size(path):
    path = Path(path)
    with path.open('rb') as stream:
        head = stream.read(24)
        stream.seek(-12, 2)
        tail = stream.read(12)
    if head[:8] != b'\x89PNG\r\n\x1a\n' or head[12:16] != b'IHDR' or tail[4:8] != b'IEND':
        raise ValueError(f'Incomplete or invalid PNG: {path}')
    return struct.unpack('>II', head[16:24])


def read_package(root):
    folder = Path((root / 'ue_transfer/latest_replay_package.txt').read_text(encoding='utf8').strip())
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
    if manifest.get('missing_inputs'):
        raise ValueError(f"Missing replay inputs: {manifest['missing_inputs']}")
    for name in ('texture_initial.png', 'texture_final.png'):
        path = folder / name
        if digest(path) != manifest['files'][name]['sha256'] or png_size(path) != (512, 512):
            raise ValueError(f'Replay texture differs from frozen manifest: {name}')
    if len(manifest['views']) != 3:
        raise ValueError('Expected three replay views')
    for view in manifest['views']:
        values = view['camera_position'] + view['camera_rotation_pitch_yaw_roll'] + [view['camera_horizontal_fov_deg']]
        if len(values) != 7 or not all(math.isfinite(v) for v in values) or not 0 < values[-1] < 180:
            raise ValueError('Invalid camera metadata')
    return folder, manifest


class PairedCapture:
    def __init__(self, unreal, root):
        self.u, self.root = unreal, root
        self.package, self.manifest = read_package(root)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')
        self.output = root / 'ue_transfer' / 'captures' / stamp
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / 'manifest.json').write_text(json.dumps(self.manifest,ensure_ascii=False,indent=2),encoding='utf8')
        self.asset_folder = '/Game/TACOReplay/' + 'Run_' + stamp
        self.handle, self.task, self.camera, self.mesh = None, None, None, None
        self.original_materials, self.mids, self.textures = {}, {}, {}
        self.camera_state, self.viewport_state = None, None
        self.index, self.phase, self.frames, self.finished = 0, 'setup', 0, False
        self.report = dict(status='preparing', engine_version=unreal.SystemLibrary.get_engine_version(),
            replay_package=str(self.package), manifest_sha256=digest(self.package / 'manifest.json'),
            asset_folder=self.asset_folder, resolution=[1920,1080],
            capture_method='UE editor high-resolution screenshot; not original Movie Render Queue configuration',
            warmup_min_seconds=5, warmup_min_slate_ticks=120,
            source_texture=self.manifest['initial_source_asset'], imported_textures={}, captures=[], errors=[],
            limitations='Only AddedColor in body slot 0 and box slot 3 is replaced. Interior/chassis/glass are unchanged. PRN optimizer textured all mesh faces; this material-domain difference is recorded, not silently removed. Editor rendering/exposure may differ from the original MRQ.')
        self.jobs = [(view, variant) for view in self.manifest['views'] for variant in ('initial','final')]
        self.write_report()

    def write_report(self):
        (self.output / 'capture_report.json').write_text(json.dumps(self.report,ensure_ascii=False,indent=2),encoding='utf8')

    def setup(self):
        u = self.u
        self.actors = u.get_editor_subsystem(u.EditorActorSubsystem)
        self.editor = u.get_editor_subsystem(u.LevelEditorSubsystem)
        if self.editor.is_in_play_in_editor():
            raise RuntimeError('Stop Play/Simulate before paired capture')
        inventory = json.loads((self.root / 'ue_transfer/ue_inventory.json').read_text(encoding='utf8'))
        if inventory['status'] != 'completed' or len(inventory['controllers']) != 1:
            raise RuntimeError('Expected one successfully inspected controller')
        info = inventory['controllers'][0]
        self.truck = self.actors.get_actor_reference(info['truck']['path'].split(':', 1)[-1])
        self.camera = self.actors.get_actor_reference(info['camera']['path'].split(':', 1)[-1])
        if not self.truck or not self.camera:
            raise RuntimeError('Open the inspected CityStreets map; truck/camera not found')
        expected = self.manifest['truck_transform']
        loc = self.truck.get_actor_location()
        rot = self.truck.get_actor_rotation()
        actual = ([loc.x,loc.y,loc.z],[rot.pitch,rot.yaw,rot.roll])
        for observed, key in zip(actual, ('truck_actor_location','truck_actor_rotation')):
            if max(abs(a-b) for a,b in zip(observed,expected[key])) > .01:
                raise RuntimeError('Truck transform differs from replay manifest')
        scale = self.truck.get_actor_scale3d()
        if max(abs(a-b) for a,b in zip([scale.x,scale.y,scale.z],expected['truck_actor_scale'])) > 1e-5:
            raise RuntimeError('Truck scale differs from replay manifest')
        components = self.truck.get_components_by_class(u.MeshComponent)
        expected_mesh_path = info['mesh_components'][0]['path']
        self.mesh = next((c for c in components if c.get_path_name()==expected_mesh_path),None)
        if self.mesh is None:
            raise RuntimeError('Inspected truck mesh component is missing')
        for slot in (0,3):
            material = self.mesh.get_material(slot)
            if not material or 'AddedColor' not in [str(v) for v in u.MaterialEditingLibrary.get_texture_parameter_names(material)]:
                raise RuntimeError(f'Slot {slot} no longer exposes AddedColor')
            self.original_materials[slot] = material
        self.camera_component = self.camera.get_component_by_class(u.CameraComponent)
        if not self.camera_component:
            raise RuntimeError('Missing CameraComponent')
        c = self.camera_component
        self.camera_state = dict(location=self.camera.get_actor_location(),rotation=self.camera.get_actor_rotation(),
            fov=c.get_editor_property('field_of_view'),aspect=c.get_editor_property('aspect_ratio'),
            constrained=c.get_editor_property('constrain_aspect_ratio'))
        self.viewport_state = dict(pilot=self.editor.get_pilot_level_actor(),game_view=self.editor.editor_get_game_view(),
                                   camera_info=u.EditorLevelLibrary.get_level_viewport_camera_info())
        # Only new textures are imported/saved; the source asset is read-only.
        source = u.load_asset(self.manifest['initial_source_asset'])
        if not source:
            raise RuntimeError('Original woven_0036 texture asset is missing; cannot match import settings')
        tasks=[]
        for variant in ('initial','final'):
            task = u.AssetImportTask()
            task.set_editor_property('filename',str(self.package/f'texture_{variant}.png'))
            task.set_editor_property('destination_path',self.asset_folder)
            task.set_editor_property('destination_name','T_'+variant)
            task.set_editor_property('automated',True)
            task.set_editor_property('replace_existing',False)
            task.set_editor_property('save',False)
            task.set_editor_property('factory',u.TextureFactory())
            tasks.append((variant,task))
        u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t for _,t in tasks])
        for variant,task in tasks:
            paths=list(task.get_editor_property('imported_object_paths'))
            if len(paths)!=1:
                raise RuntimeError(f'Expected one imported texture: {variant}: {paths}')
            tex=u.load_asset(paths[0])
            settings={}
            for name in ('srgb','compression_settings','filter','mip_gen_settings','lod_group','lod_bias'):
                value=source.get_editor_property(name)
                tex.set_editor_property(name,value)
                settings[name]=value if isinstance(value,(int,float,bool,str)) else str(value)
            tex.set_editor_property('address_x',u.TextureAddress.TA_WRAP)
            tex.set_editor_property('address_y',u.TextureAddress.TA_WRAP)
            if not u.EditorAssetLibrary.save_loaded_asset(tex):
                raise RuntimeError('Could not save new imported texture')
            self.textures[variant]=tex
            self.report['imported_textures'][variant]=dict(path=tex.get_path_name(),settings=settings,
                addressing='TA_WRAP',png_sha256=digest(self.package/f'texture_{variant}.png'))
        for slot,material in self.original_materials.items():
            mid=self.mesh.create_dynamic_material_instance(slot,material)
            if not mid:
                raise RuntimeError(f'Could not create temporary material instance for slot {slot}')
            self.mids[slot]=mid
        c.set_editor_property('aspect_ratio',1920/1080)
        c.set_editor_property('constrain_aspect_ratio',True)
        self.editor.editor_set_viewport_realtime(True)
        self.editor.editor_set_game_view(True)
        self.editor.pilot_level_actor(self.camera)
        self.report['status']='capturing'
        self.write_report()
        self.begin_job()
        self.handle=u.register_slate_post_tick_callback(self.tick)
        u.log(f'TACO paired capture running: {self.output}. Keep UE foreground; do not play/move/save the scene.')

    def begin_job(self):
        view,variant=self.jobs[self.index]
        pos=view['camera_position']; pitch,yaw,roll=view['camera_rotation_pitch_yaw_roll']
        self.camera.set_actor_location_and_rotation(self.u.Vector(*pos),self.u.Rotator(pitch=pitch,yaw=yaw,roll=roll),False,True)
        self.camera_component.set_field_of_view(view['camera_horizontal_fov_deg'])
        for mid in self.mids.values():
            mid.set_texture_parameter_value('AddedColor',self.textures[variant])
        self.expected_file=self.output/f"{view['sample_id']}_{variant}.png"
        self.task=None;self.phase='warmup';self.frames=0;self.started=time.monotonic();self.deadline=self.started+180
        self.u.log(f"TACO [{self.index+1}/6] {view['sample_id']} {variant}: settling")

    def tick(self,delta_seconds):
        if self.finished:return
        try:
            if time.monotonic()>self.deadline:
                raise TimeoutError(f'Timed out: {self.expected_file.name}')
            if self.phase=='warmup':
                self.frames+=1
                self.editor.editor_invalidate_viewports()
                if self.frames>=120 and time.monotonic()-self.started>=5:
                    self.task=self.u.AutomationLibrary.take_high_res_screenshot(1920,1080,str(self.expected_file),
                        camera=self.camera,mask_enabled=False,capture_hdr=False,delay=0.,force_game_view=True)
                    if not self.task or not self.task.is_valid_task():
                        raise RuntimeError('UE did not create a screenshot task. Keep a perspective viewport open.')
                    self.phase='screenshot'
            elif self.phase=='screenshot' and self.task.is_task_done():
                candidates=list(self.output.glob(self.expected_file.stem+'*.png'))
                if not candidates:return  # image encoder can finish after the task
                if len(candidates)!=1:raise RuntimeError('Ambiguous screenshot files')
                path=candidates[0]
                try:
                    size=png_size(path)
                except (ValueError,OSError):return
                if size!=(1920,1080):raise ValueError(f'Unexpected screenshot size {size}')
                if path!=self.expected_file:path.rename(self.expected_file)
                view,variant=self.jobs[self.index]
                self.report['captures'].append(dict(sample_id=view['sample_id'],variant=variant,
                    filename=self.expected_file.name,sha256=digest(self.expected_file),camera=view))
                self.write_report()
                self.index+=1
                if self.index==len(self.jobs):self.finish()
                else:self.begin_job()
        except Exception as exc:
            self.finish(exc)

    def finish(self,error=None):
        if self.finished:return
        self.finished=True
        if error:self.report['errors'].append(f'{type(error).__name__}: {error}')
        cleanup=[]
        if self.handle is not None:
            try:self.u.unregister_slate_post_tick_callback(self.handle)
            except Exception as exc:cleanup.append(str(exc))
        if self.mesh:
            for slot,material in self.original_materials.items():
                try:self.mesh.set_material(slot,material)
                except Exception as exc:cleanup.append(str(exc))
        if self.camera_state:
            try:
                s=self.camera_state
                self.camera.set_actor_location_and_rotation(s['location'],s['rotation'],False,True)
                self.camera_component.set_field_of_view(s['fov'])
                self.camera_component.set_editor_property('aspect_ratio',s['aspect'])
                self.camera_component.set_editor_property('constrain_aspect_ratio',s['constrained'])
            except Exception as exc:cleanup.append(str(exc))
        if self.viewport_state:
            try:
                self.editor.eject_pilot_level_actor()
                if self.viewport_state['pilot']:self.editor.pilot_level_actor(self.viewport_state['pilot'])
                elif self.viewport_state['camera_info']:
                    self.u.EditorLevelLibrary.set_level_viewport_camera_info(*self.viewport_state['camera_info'])
                self.editor.editor_set_game_view(self.viewport_state['game_view'])
            except Exception as exc:cleanup.append(str(exc))
        self.report['cleanup_errors']=cleanup
        self.report['status']='failed' if self.report['errors'] or cleanup else 'completed'
        self.report['map_saved']=False
        self.write_report()
        self.u.log(f"TACO capture {self.report['status']}: {self.output / 'capture_report.json'}")


def start():
    raise RuntimeError(
        'RETIRED: batch UE capture is disabled after a real editor/GPU-reset incident. '
        'Use ue_single_view.py and separate native HighResShot commands; '
        'do not reactivate the Slate screenshot callback workflow.')


if __name__=='__main__':
    start()
