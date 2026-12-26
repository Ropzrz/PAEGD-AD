"""Replay input and async controller tests; no actual UE render is simulated as evidence."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from capture_ue_pairs import PairedCapture, digest, png_size, read_package, start


class ReplayTests(unittest.TestCase):
    def test_retired_entry_point_stops_before_importing_unreal(self):
        with self.assertRaisesRegex(RuntimeError,'RETIRED'):
            start()

    def fixture(self, root):
        package=root/'package';package.mkdir()
        manifest=dict(missing_inputs=[],files={},views=[])
        for variant in ('initial','final'):
            path=package/f'texture_{variant}.png'
            Image.new('RGB',(512,512),(100,120,140)).save(path)
            manifest['files'][path.name]=dict(sha256=digest(path))
        manifest['views']=[dict(sample_id=sid,camera_position=[1.,2.,3.],camera_rotation_pitch_yaw_roll=[0.,0.,0.],camera_horizontal_fov_deg=90.)
                           for sid in ('4386','3941','4455')]
        manifest['initial_source_asset']='/Game/Test.Source'
        (package/'manifest.json').write_text(json.dumps(manifest))
        (root/'ue_transfer').mkdir()
        (root/'ue_transfer/latest_replay_package.txt').write_text(str(package))
        return package

    def test_real_manifest_and_initial_hash_are_complete(self):
        root=Path(__file__).resolve().parent
        if root.name == 'code' and (root.parent/'project.py').is_file():
            root=root.parent
        folder,manifest=read_package(root)
        self.assertEqual(manifest['missing_inputs'],[])
        self.assertEqual(png_size(folder/'texture_initial.png'),(512,512))

    def test_changed_input_and_truncated_png_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);package=self.fixture(root)
            path=package/'texture_initial.png'
            path.write_bytes(path.read_bytes()[:-12])
            with self.assertRaises(ValueError):read_package(root)
            with self.assertRaises(ValueError):png_size(path)

    def runner(self,root):
        u=MagicMock()
        u.SystemLibrary.get_engine_version.return_value='test-double'
        runner=PairedCapture(u,root)
        runner.camera=MagicMock();runner.camera_component=MagicMock();runner.mesh=MagicMock();runner.editor=MagicMock()
        runner.original_materials={0:object(),3:object()}
        runner.mids={0:MagicMock(),3:MagicMock()}
        runner.textures={'initial':object(),'final':object()}
        runner.handle='test-callback'
        def screenshot(w,h,filename,**kwargs):
            Image.new('RGB',(w,h)).save(filename)
            task=MagicMock();task.is_valid_task.return_value=True;task.is_task_done.return_value=True
            return task
        u.AutomationLibrary.take_high_res_screenshot.side_effect=screenshot
        return runner,u

    def test_six_async_tasks_have_distinct_files_and_restore_materials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);runner,u=self.runner(root)
            with patch('capture_ue_pairs.time.monotonic',return_value=0.) as clock:
                runner.begin_job()
                for i in range(6):
                    runner.frames=120;clock.return_value=(i+1)*6.
                    runner.tick(.01);runner.tick(.01)
            self.assertTrue(runner.finished)
            self.assertEqual(runner.report['status'],'completed')
            self.assertEqual(len(runner.report['captures']),6)
            self.assertEqual(len(set(r['filename'] for r in runner.report['captures'])),6)
            self.assertEqual(runner.mesh.set_material.call_count,2)
            u.unregister_slate_post_tick_callback.assert_called_once_with('test-callback')

    def test_invalid_task_fails_and_restores_materials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);runner,u=self.runner(root)
            u.AutomationLibrary.take_high_res_screenshot.side_effect=None
            u.AutomationLibrary.take_high_res_screenshot.return_value.is_valid_task.return_value=False
            with patch('capture_ue_pairs.time.monotonic',return_value=0.) as clock:
                runner.begin_job();runner.frames=120;clock.return_value=6.
                runner.tick(.01)
            self.assertTrue(runner.finished)
            self.assertEqual(runner.report['status'],'failed')
            self.assertEqual(runner.mesh.set_material.call_count,2)


if __name__=='__main__':unittest.main()
