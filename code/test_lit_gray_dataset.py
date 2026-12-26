"""Protect the train/validation boundary and forbid silent old-gray fallback."""
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from lit_gray_dataset import GRAY_POLICY, sha, validate_gray_manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.metadata = self.root/'source.json'; self.metadata.write_text('{}')
        self.reference = self.root/'reference.png'
        Image.new('RGB',(1920,1080),(127,127,127)).save(self.reference)
        self.gray = self.root/'gray.png'; self.gray.write_bytes(self.reference.read_bytes())
        self.plan = self.root/'plan.json'
        self.plan.write_text(json.dumps(dict(sample_ids={'train':['0001'],'validation':[],'monitored':[]},
                                             dataset_metadata_sha256={'0001':sha(self.metadata)})))
        self.samples = [dict(sample_id='0001',json_path=self.metadata,files={'x_ref':self.reference})]
        self.manifest = dict(schema_version=1,status='completed',gray_input_policy=GRAY_POLICY,
            source_adaptation_plan_sha256=sha(self.plan),role_counts={'train':1,'validation':0,'monitored':0},
            samples=[dict(sample_id='0001',role='train',png='gray.png',png_sha256=sha(self.gray),
                          source_metadata_sha256=sha(self.metadata),reference_sha256=sha(self.reference))])

    def check(self):
        path=self.root/'manifest.json';path.write_text(json.dumps(self.manifest))
        return validate_gray_manifest(path,self.plan,self.samples)

    def test_valid_collection(self):
        files,_=self.check();self.assertEqual(files['0001'],self.gray)

    def test_rejects_incomplete(self):
        self.manifest['status']='collecting'
        with self.assertRaises(ValueError):self.check()

    def test_rejects_monitored_relabel(self):
        self.manifest['samples'][0]['role']='monitored'
        with self.assertRaises(ValueError):self.check()

    def test_rejects_missing_sample(self):
        self.manifest['samples']=[]
        with self.assertRaises(ValueError):self.check()

    def test_rejects_modified_pixels(self):
        Image.new('RGB',(1920,1080),(120,120,120)).save(self.gray)
        with self.assertRaises(ValueError):self.check()

    def test_rejects_modified_reference(self):
        self.reference.write_bytes(b'changed')
        with self.assertRaises(ValueError):self.check()

    def test_rejects_path_escape(self):
        self.manifest['samples'][0]['png']='../outside.png'
        with self.assertRaises(ValueError):self.check()


if __name__=='__main__':unittest.main()
