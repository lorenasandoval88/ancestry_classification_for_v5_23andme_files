"""Exercise single-task staging, idempotent replay and default dispatch without Google credentials."""
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from common import STEPS, copy_object, identity, load_config


class SingleJobTests(unittest.TestCase):
    def test_default_route_from_node(self):
        output = subprocess.check_output(['node', ROOT/'index.js', '--dry-run'], text=True)
        plan = json.loads(output)
        self.assertEqual(plan['mode'], 'all')
        self.assertEqual(plan['steps'], STEPS)
        self.assertFalse(plan['cloud_reads_or_writes'])

    def test_reject_changed_raw_source_before_copy(self):
        with patch('common.info', return_value={'generation': '2'}), patch('common.run') as run:
            with self.assertRaisesRegex(ValueError, 'changed since staging'):
                copy_object('gs://test/source', 'gs://test/output', {'generation': '1'})
            run.assert_not_called()

    def test_staging_with_synthetic_bucket_objects(self):
        cfg = load_config()
        cfg.update(expected_v5_files=1, expected_participants=1, expected_genotype_files=1)
        cfg['expected_sha256'] = {'kinship': hashlib.sha256(b'kin').hexdigest()}
        name = 'geneticFiles/demo_calls.txt'
        people = [{'id':'demo','files':[{'chipClassification':'v5','genomeBuild':'37',
                                         'genomeBuildFiles':[{'gcsPath':name}]}]}]
        chips = [{'classification':'v5','genomeBuild':'37','targetBuild':'37',
                  'status':'processed','objectName':name,'fileName':'demo_calls.txt',
                  'matches':{'v5':{'matchRate':1.0}}}]
        objects = {}
        sources = cfg['sources']
        for key, data in [('participants', people), ('chip_report', chips)]:
            objects[sources[key]] = json.dumps(data).encode()
        for key, start, stop in [('train',0,2003),('test',2003,2504)]:
            members = ''.join(f'S{i}\n' for i in range(start,stop)).encode()
            objects[sources[key]] = members
            objects[cfg['baseline_split'][key]] = b'#IID\n' + members
        for key, data in [('manifest',b'v5'),('panel',b'labels'),('kinship',b'kin')]:
            objects[sources[key]] = data
        raw = sources['raw_root'] + '/' + name
        objects[raw] = b'# synthetic'
        for n in range(1,23):
            vcf = f"{cfg['reference_root']}/ALL.chr{n}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
            objects[vcf] = objects[vcf + '.tbi'] = b'synthetic'

        def metadata(uri):
            data = objects[uri]
            return identity({'size':len(data),'generation':1,
                             'md5Hash':base64.b64encode(hashlib.md5(data).digest()).decode()})

        def write(uri, data):
            if objects.setdefault(uri, data) != data:
                raise AssertionError('Conflicting immutable write')
            return metadata(uri)

        def download(uri, path, expected):
            self.assertEqual(metadata(uri), expected)
            path.write_bytes(objects[uri])
            return path

        with patch.multiple(bootstrap, info=metadata, copy_object=lambda src,dst: write(dst,objects[src]),
                            get=download, put=lambda path,uri: write(uri,path.read_bytes())):
            result = bootstrap.stage(cfg, 'example')
            self.assertEqual(result, bootstrap.stage(cfg, 'example'))
        self.assertEqual(len(result['reference_objects']),44)
        self.assertEqual(result['raw_objects'],{raw:metadata(raw)})
        output = cfg['output_root']
        self.assertEqual(json.loads(objects[f'{output}/source/example/config.json']),result)
        for step in STEPS:
            self.assertIn(f'{output}/{step}/source/example/step.py',objects)
        self.assertIn(f'{output}/{STEPS[0]}/source/example/v5_autosomal_b37.tsv.gz', objects)


if __name__ == '__main__':
    unittest.main(verbosity=2)
