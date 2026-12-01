import base64
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile
import zlib

from engine import run_trial, scenes_for, validate_config
from inspection import InspectionStore, add_decision, with_decision
from quality import assess_trial, assess_capture, validate_telemetry
from server import Handler, Store, ThreadingHTTPServer
from test_project import wait_idle
import vision


def png():
    """A valid flat-color fixture, unrelated to production capture data."""
    def chunk(kind, data):
        return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data))
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',640,480,8,2,0,0,0))
            +chunk(b'IDAT',zlib.compress((b'\0'+b'\x80\x80\x80'*640)*480))+chunk(b'IEND',b''))


def telemetry(duration=1):
    return {'action_description':'关节目标 / rad', 'state_description':'关节实测 / rad',
            'clock_alignment':'相同采集时钟，t=0 与视频首帧对应',
            'samples':[{'t':round(i*.02,4),'action':[.1,.2],'state':[.1,.2]} for i in range(round(duration/.02)+1)]}


class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene=scenes_for(validate_config({}))[3]
        cls.success=run_trial(scene,'feedback')
        cls.failure=run_trial(scene,'fixed')

    def test_failed_task_is_usable_for_analysis_only(self):
        self.assertEqual(assess_trial(self.success)['status'],'usable')
        self.assertEqual(assess_trial(self.failure)['status'],'usable')
        q=assess_trial(self.failure,purpose='demonstration')
        self.assertEqual(q['status'],'recapture')
        self.assertEqual([i['code'] for i in q['issues']],['need_success'])

    def test_missing_samples_nonfinite_and_hash_are_detected(self):
        for mutate, code in [
            (lambda t:t['trace'].__delitem__(slice(10,20)),'trace_gap'),
            (lambda t:t['frames'][2]['cup'].__setitem__(0,float('nan')),'frames'),
            (lambda t:t['trace'].__delitem__(slice(0,10)),'trace_boundary'),
            (lambda t:t['events'].clear(),'events'),
            (lambda t:t.update(model_sha256='bad'),'model')]:
            with self.subTest(code=code):
                trial=deepcopy(self.success);mutate(trial)
                self.assertIn(code,[i['code'] for i in assess_trial(trial,self.success['model_sha256'])['issues']])
        trial=deepcopy(self.success)
        trial['frames'].insert(2,deepcopy(trial['frames'][1]))
        self.assertEqual(assess_trial(trial)['status'],'usable','事件帧允许重复时间戳')

    def test_manual_decision_is_scoped_and_does_not_replace_rules(self):
        automatic=assess_trial(self.failure,purpose='demonstration');record={}
        add_decision(record,automatic,'usable','只用于失败分析，不作为成功示范')
        result=with_decision(automatic,record)
        self.assertEqual(result['status'],'recapture')
        self.assertEqual(result['effective_status'],'usable')
        updated=with_decision(assess_trial(self.failure,purpose='analysis'),record)
        self.assertTrue(updated['decision_stale'])
        add_decision(record,automatic,'auto','恢复成功示范用途要求')
        self.assertEqual(with_decision(automatic,record)['effective_status'],'recapture')
        self.assertEqual(len(record['decisions']),2)

    def test_capture_needs_visual_confirmation_and_motion_records(self):
        record={'kind':'video','purpose':'motion','media':{'width':640,'height':480,'duration':1,'decoded':True}}
        self.assertEqual(assess_capture(record)['status'],'recapture')
        record['visual_checks']={k:'pass' for k in ('visibility','sharpness','lighting')}
        self.assertEqual(assess_capture(record,telemetry())['status'],'usable')
        sparse=telemetry();sparse['samples']=[sparse['samples'][0],sparse['samples'][-1]]
        self.assertEqual(assess_capture(record,sparse)['status'],'review')
        broken=telemetry();del broken['samples'][10:30]
        self.assertEqual(assess_capture(record,broken)['status'],'recapture')

    def test_telemetry_rejects_bad_clock_dimension_and_numbers(self):
        for mutate in [lambda r:r[1].update(t=0),lambda r:r[1].update(action=[]),
                       lambda r:r[1].update(state=[1]),lambda r:r[1].update(t=3),
                       lambda r:r[1].update(action=[float('inf'),0])]:
            value=telemetry();mutate(value['samples'])
            with self.assertRaises(ValueError):validate_telemetry(value,1)


class ReviewWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.store=Store(Path(self.tmp.name)/'runs')
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler);self.server.store=self.store
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.addCleanup(self.server.server_close);self.addCleanup(self.server.shutdown)
        self.base=f'http://127.0.0.1:{self.server.server_port}'

    def request(self,path,data=None,headers=None,raw=False):
        body=data if raw else None if data is None else json.dumps(data).encode()
        return urlopen(Request(self.base+path,data=body,headers=headers or {'Content-Type':'application/json'}),timeout=30)

    def upload(self):
        query=urlencode({'name':'验证素材.png','meta':json.dumps({'width':640,'height':480,'duration':0,'decoded':True})})
        return json.load(self.request('/api/captures/import?'+query,png(),{'Content-Type':'application/octet-stream'},True))

    def test_import_seek_bookmark_decision_reload_export_and_origin(self):
        record=self.upload();rid=record['id'];path=f'/api/captures/{rid}'
        self.assertEqual(record['quality']['status'],'review')
        response=self.request(path+'/media',headers={'Range':'bytes=5-20'})
        self.assertEqual(response.status,206);self.assertEqual(response.read(),png()[5:21])
        with self.assertRaises(HTTPError) as exc:self.request(path+'/media',headers={'Range':'bytes=999999-'})
        self.assertEqual(exc.exception.code,416)
        self.request(path+'/bookmark',{'t':0,'note':'验证：检查表面纹理'})
        with self.assertRaises(HTTPError) as exc:self.request(path+'/bookmark',{'t':1,'note':'超范围'})
        self.assertEqual(exc.exception.code,400)
        self.request(path+'/settings',{'purpose':'visual','target':'杯子','visual_checks':{k:'pass' for k in ('visibility','sharpness','lighting')}})
        self.request(path+'/decision',{'status':'review','reason':'需增加背面视角'})
        record=json.load(self.request(path))
        self.assertEqual(record['quality']['effective_status'],'review')
        self.assertEqual(record['quality']['status'],'usable')
        self.assertEqual(InspectionStore(self.store.inspection.root).get(rid)['bookmarks'][0]['t'],0)
        with zipfile.ZipFile(io.BytesIO(self.request(path+'/export').read())) as archive:
            manifest=json.loads(archive.read('manifest.json'))
            for name,entry in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),entry['sha256'])
        self.request(path+'/settings',{'purpose':'motion','target':'杯子','visual_checks':{}})
        record=json.load(self.request(path));self.assertTrue(record['quality']['decision_stale'])
        self.assertEqual(record['quality']['effective_status'],'recapture')
        with self.assertRaises(HTTPError) as exc:self.request(path+'/bookmark',{'t':0,'note':'x'},{'Content-Type':'application/json','Origin':'https://foreign.example'})
        self.assertEqual(exc.exception.code,403)

    def test_unconfigured_or_malformed_vision_never_creates_fake_results(self):
        record=self.upload();path=f'/api/captures/{record["id"]}'
        image='data:image/png;base64,'+base64.b64encode(png()).decode()
        with patch('vision.configuration',return_value={'base_url':'','model':'','api_key':''}):
            self.assertFalse(json.load(self.request('/api/vision/config'))['ready'])
            with self.assertRaises(HTTPError) as exc:self.request(path+'/analyze',{'t':0,'image':image})
            self.assertEqual(exc.exception.code,503)
        self.assertEqual(json.load(self.request(path))['analyses'],[])
        with self.assertRaises(HTTPError) as exc:self.request(path+'/bookmark',b'{"t":NaN,"note":"bad"}',raw=True)
        self.assertEqual(exc.exception.code,400)

    def test_simulation_review_survives_reload_and_exports(self):
        job=self.store.create({},'review-workflow');rid=job['id'];wait_idle(self.store)
        path=f'/api/runs/{rid}'
        q=json.load(self.request(path+'/quality'))
        self.assertEqual(q['counts']['usable'],24)
        payload={'slot':'S004-fixed','purpose':'analysis','kind':'bookmark','t':.4,'note':'查看抓取阶段'}
        self.request(path+'/inspection',payload)
        self.request(path+'/inspection',{**payload,'kind':'decision','status':'review','reason':'核对抓取事件'})
        reloaded=Store(self.store.root)
        row=next(r for r in reloaded.quality(rid)['rows'] if r['slot']=='S004-fixed')
        self.assertEqual(row['annotations']['bookmarks'][0]['t'],.4)
        self.assertEqual(row['quality']['effective_status'],'review')
        demo=json.load(self.request(path+'/quality?purpose=demonstration'))
        self.assertGreater(demo['counts']['recapture'],0)
        row=next(r for r in demo['rows'] if r['slot']=='S004-fixed')
        self.assertTrue(row['quality']['decision_stale'])
        with zipfile.ZipFile(io.BytesIO(self.request(path+'/export').read())) as archive:
            self.assertIn('quality.json',archive.namelist());self.assertIn('recollection.csv',archive.namelist())
            self.assertIn('核对抓取事件',archive.read('recollection.csv').decode('utf-8-sig'))


class ProviderTests(unittest.TestCase):
    def test_invalid_configuration_does_not_break_core_or_echo_secret(self):
        with patch('vision.configuration',return_value={'base_url':'http://[invalid','model':'test','api_key':'secret'}):
            self.assertFalse(vision.public_config()['ready'])
        config={'base_url':'http://localhost:1/v1','model':'test','api_key':'private-key\ninvalid'}
        with patch('vision.configuration',return_value=config):
            with self.assertRaises(vision.VisionUnavailable) as exc:
                vision.analyze('data:image/png;base64,'+base64.b64encode(png()).decode())
            self.assertNotIn('private-key',str(exc.exception))

    def test_replaced_telemetry_keeps_prior_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=InspectionStore(tmp)
            record=store.create('test.mp4',b'\x00\x00\x00\x14ftypisom\0\0\0\0',{'width':640,'height':480,'duration':1,'decoded':True})
            rid=record['id'];first=telemetry()
            store.update(rid,'telemetry',first)
            second=telemetry();second['samples'][1]['action']=[.2,.3]
            record=store.update(rid,'telemetry',second)
            self.assertEqual(len(record['telemetry_history']),2)
            with zipfile.ZipFile(io.BytesIO(store.export(rid))) as archive:
                self.assertEqual(json.loads(archive.read('telemetry.json')),second)
                self.assertEqual(json.loads(archive.read(record['telemetry_history'][0]['file'])),first)

    def test_compatible_provider_request_evidence_persistence_and_failure(self):
        requests=[]
        class Provider(BaseHTTPRequestHandler):
            mode='ok'
            def log_message(self,*args): pass
            def do_POST(self):
                requests.append((self.path,self.headers.get('Authorization'),json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                if self.mode=='redirect':
                    self.send_response(302);self.send_header('Location','http://example.invalid');self.end_headers();return
                answer={'summary':'接口测试结果，不是真实物体识别','objects':[{'name':'验证物体','visible_texture':'仅为协议测试','evidence':'测试响应','material_hypothesis':'无法确定','confidence':'low'}], 'suggested_capture':['补拍侧面']}
                body=json.dumps({'choices':[{'message':{'content':json.dumps(answer)}}]}).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        provider=ThreadingHTTPServer(('127.0.0.1',0),Provider)
        threading.Thread(target=provider.serve_forever,daemon=True).start()
        self.addCleanup(provider.server_close);self.addCleanup(provider.shutdown)
        config={'base_url':f'http://127.0.0.1:{provider.server_port}/v1','model':'test-vision','api_key':'test-only-secret'}
        image='data:image/png;base64,'+base64.b64encode(png()).decode()
        with tempfile.TemporaryDirectory() as tmp,patch('vision.configuration',return_value=config):
            self.assertNotIn('test-only-secret',json.dumps(vision.public_config()))
            store=InspectionStore(tmp);record=store.create('fixture.png',png(),{'width':640,'height':480,'duration':0,'decoded':True})
            result=store.vision(record['id'],{'t':0,'image':image})
            evidence=result['analyses'][0]
            self.assertEqual(evidence['image_sha256'],hashlib.sha256(png()).hexdigest())
            self.assertIn('不能测定',evidence['result']['limitations'][-1])
            path,authorization,payload=requests[0]
            self.assertEqual(path,'/v1/chat/completions');self.assertEqual(authorization,'Bearer test-only-secret')
            self.assertEqual(payload['messages'][1]['content'][1]['image_url']['url'],image)
            self.assertEqual(payload['response_format'],{'type':'json_object'})
            with zipfile.ZipFile(io.BytesIO(store.export(record['id']))) as archive:
                self.assertEqual(archive.read(evidence['image_file']),png())
                self.assertNotIn(b'test-only-secret',archive.read('review.json'))
            Provider.mode='redirect'
            with self.assertRaises(vision.VisionUnavailable):store.vision(record['id'],{'t':0,'image':image})
            self.assertEqual(len(store.get(record['id'])['analyses']),1)


if __name__=='__main__':unittest.main(verbosity=2)
