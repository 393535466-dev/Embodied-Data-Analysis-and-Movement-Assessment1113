import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from engine import RULES, canonical_hash, model_xml, run_trial, scenes_for, success_pose, summarize, validate_config
from server import Handler, Store, ThreadingHTTPServer
from verify_export import verify


def wait_idle(store, limit=60):
    end=time.monotonic()+limit
    while store.active and time.monotonic()<end:
        time.sleep(.02)
    if store.active:
        raise AssertionError("任务未在期限内结束")


class PhysicsTests(unittest.TestCase):
    def test_validation_and_repeatable_scenes(self):
        for bad in [{"seed":1.2},{"seed":True},{"mass_low":float('nan')},{"friction_low":.9},{"mode":"unknown"}]:
            with self.assertRaises(ValueError): validate_config(bad)
        a=scenes_for(validate_config({})); b=scenes_for(validate_config({}))
        self.assertEqual(a,b);self.assertEqual(len(a),12)
        full=scenes_for(validate_config({"mode":"full"}))
        self.assertEqual(len(full),120);self.assertEqual(len({s['id'] for s in full}),120)
        self.assertNotEqual(a,scenes_for(validate_config({"seed":43})))

    def test_success_requires_release_target_and_stability_inputs(self):
        position=np.array([.25,0,.045]); rotation=np.eye(3); velocity=np.zeros(6)
        self.assertTrue(success_pose(position,rotation,velocity,True))
        self.assertFalse(success_pose(position,rotation,velocity,False))
        self.assertFalse(success_pose(np.array([.3,0,.045]),rotation,velocity,True))
        velocity[3]=.1; self.assertFalse(success_pose(position,rotation,velocity,True))

    def test_real_physics_repeat_and_event_order(self):
        scene=scenes_for(validate_config({}))[3]
        a=run_trial(scene,"feedback"); b=run_trial(scene,"feedback")
        self.assertEqual(a['frames'],b['frames'])
        self.assertEqual(a['result'],'success')
        events={e['type']:e['t'] for e in a['events']}
        self.assertLess(events['contact'],events['liftoff'])
        self.assertLess(events['liftoff'],events['release'])
        self.assertGreaterEqual(a['duration']-events['release'],.998)
        self.assertTrue(all(np.isfinite(a['trace']).ravel()))
        self.assertEqual(a['trace'][-1][0],a['duration'])
        self.assertLess(abs(a['frames'][-1]['cup'][0]-.25),.03)
        self.assertTrue(any(f['t']==events['liftoff'] and f['stage']=='移动' for f in a['frames']))
        self.assertGreater(max(a['peak_force']),0)
        fixed=run_trial(scene,'fixed')
        self.assertEqual(fixed['result'],'lift_failed')
        cancelled=run_trial(scene,'fixed',lambda:True)
        self.assertEqual(cancelled['result'],'cancelled')

    def test_statistics_denominator_and_duplicates(self):
        rows=[{'id':'S001-fixed','scene_id':'S001','policy':'fixed','result':'success','success':True,'duration':1,'label':'成功'},
              {'id':'S001-feedback','scene_id':'S001','policy':'feedback','result':'timeout','success':False,'duration':2,'label':'超时'}]
        report=summarize(rows,1)
        self.assertEqual(report['groups']['fixed']['rate'],1)
        self.assertEqual(report['groups']['feedback']['rate'],0)
        self.assertEqual(report['paired']['fixed_only'],1)
        self.assertIsNone(report['groups']['feedback']['success_median_s'])
        self.assertIsNone(summarize(rows,2)['groups']['fixed']['rate'])
        with self.assertRaises(ValueError):summarize(rows+rows,1)


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.store=Store(Path(cls.tmp.name)/'runs')
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.server.store=cls.store
        cls.base=f'http://127.0.0.1:{cls.server.server_port}'
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.tmp.cleanup()

    def request(self,path,data=None,origin=None):
        headers={'Content-Type':'application/json'}
        if origin: headers['Origin']=origin
        req=Request(self.base+path,data=None if data is None else json.dumps(data).encode(),headers=headers)
        return urlopen(req,timeout=30)

    def test_api_workflow_cancel_resume_export_review(self):
        self.assertEqual(json.load(self.request('/api/meta'))['mujoco'],'4.0.1')
        with self.assertRaises(HTTPError) as ex:self.request('/api/runs',{'config':{},'request_id':'evil'},'https://unrelated.example')
        self.assertEqual(ex.exception.code,403)
        job=json.load(self.request('/api/runs',{'config':{},'request_id':'workflow'})); rid=job['id']
        duplicate=json.load(self.request('/api/runs',{'config':{},'request_id':'workflow'}))
        self.assertEqual(rid,duplicate['id'])
        self.request(f'/api/runs/{rid}/cancel',{})
        wait_idle(self.store)
        incomplete=json.load(self.request(f'/api/runs/{rid}'))
        self.assertEqual(incomplete['status'],'cancelled')
        self.assertFalse(incomplete['summary']['complete'])
        self.assertIsNone(incomplete['summary']['groups']['fixed']['rate'])
        self.request(f'/api/runs/{rid}/resume',{})
        wait_idle(self.store)
        done=json.load(self.request(f'/api/runs/{rid}'))
        self.assertEqual(done['status'],'complete',done.get('message'))
        self.assertEqual(len(done['trials']),24)
        self.assertEqual(len({t['id'] for t in done['trials']}),24)
        self.assertEqual(sum(done['summary']['paired'].values()),12)
        trial=json.load(self.request(f'/api/runs/{rid}/trials/S004-feedback'))
        self.assertTrue(trial['success']);self.assertTrue(trial['frames'])
        for note in ['首次观察','补充观察']:
            self.request(f'/api/runs/{rid}/review',{'slot':'S004-feedback','note':note})
        done=json.load(self.request(f'/api/runs/{rid}'))
        self.assertEqual(len(done['reviews']['S004-feedback']),2)
        archive=Path(self.tmp.name)/'evidence.zip'
        archive.write_bytes(self.request(f'/api/runs/{rid}/export').read())
        self.assertEqual(verify(archive)['summary'],done['summary'])
        reloaded=Store(self.store.root)
        self.assertEqual(reloaded.view(reloaded.jobs[rid])['summary'],done['summary'])
        # Tampering must be detected even if the archive is still a valid ZIP.
        bad=Path(self.tmp.name)/'bad.zip'
        with zipfile.ZipFile(archive) as src,zipfile.ZipFile(bad,'w') as dest:
            for name in src.namelist(): dest.writestr(name,b'corrupt' if name=='results.csv' else src.read(name))
        with self.assertRaises(ValueError):verify(bad)


if __name__=='__main__':unittest.main(verbosity=2)
