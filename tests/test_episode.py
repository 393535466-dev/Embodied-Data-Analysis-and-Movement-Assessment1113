import base64
from copy import deepcopy
import hashlib
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
import zipfile

from episode import (SCENE_PROMPT, WINDOW_PROMPT, make_plan, normalize_scene,
                     normalize_window, telemetry_excerpt, EpisodeStore)
import test_review as review_fixtures
from test_review import png, telemetry

IMAGE = 'data:image/png;base64,' + base64.b64encode(png()).decode()
TASK = {'goal':'拾取蓝色盒子放到右侧托盘','success_criteria':'盒子进入托盘并在松开后稳定'}


def mock_model(prompt, content):
    if prompt == SCENE_PROMPT:
        result = {'summary':'协议测试：多物体场景','readiness':'ready','objects':[
            {'name':'蓝色盒子','position':'左侧','visible_features':'蓝色矩形，表面有纹理','material_hypothesis':'材质不能确定','grasp_considerations':['确认接触面']},
            {'name':'托盘','position':'右侧','visible_features':'边缘可见'}],
            'target_description':'左侧蓝色盒子','environment':['测试环境观察'],'capture_plan':['保持目标与夹爪可见'],'questions':[],'limitations':['本响应仅用于接口测试']}
    elif prompt == WINDOW_PROMPT:
        window=json.loads(content[0]['text'])['window'];index=window['index']
        issue={'stage':'抓取','category':'未抓住','start':window['start'],'end':window['start']+.5,
               'observed_problem':'测试预设：夹爪闭合但目标未被带起','evidence':[f'w{index}f0'],
               'cause_hypotheses':['测试假设：接近位置可能有偏差'],'missing_evidence':['同步位姿和力记录'],
               'adjustments':['复核接近位姿后重新采集并对比'],'confidence':'low'}
        result={'summary':'协议测试段落','outcome':'uncertain','stages':[{'stage':'抓取','start':window['start'],
                'end':window['start']+.5,'observation':'测试阶段观察','evidence':[f'w{index}f0']}],
                'issues':[issue] if index==0 else [],'limitations':['预设响应，不代表真实识别']}
    else:
        result={'summary':'协议测试完整流程，不代表真实模型效果','outcome':'uncertain','reason':'仅验证数据流',
                'priority_issue_refs':['w0i0'],'adjustment_plan':['核验同步记录后复采'],'limitations':['原因尚未证实']}
    return {'model':'LOCAL-QA-MOCK','provider':'localhost','result':result}


class EpisodeRulesTests(unittest.TestCase):
    def test_plan_covers_all_time_and_overlaps_without_silent_truncation(self):
        for duration in (3,10,11,23.7,600):
            plan=make_plan(duration)
            self.assertEqual(plan[0]['start'],0);self.assertEqual(plan[-1]['end'],duration)
            for left,right in zip(plan,plan[1:]):
                self.assertLess(right['start'],left['end'])
            for row in plan:
                self.assertLessEqual(row['end']-row['times'][-1],.011)
                self.assertTrue(all(b-a<=.501 for a,b in zip(row['times'],row['times'][1:])))
        for invalid in (0,601,float('nan'),True):
            with self.assertRaises(ValueError):make_plan(invalid)

    def test_ambiguous_or_missing_object_requires_clarification(self):
        result=mock_model(SCENE_PROMPT,[])['result'];result['questions']=['左右两个盒子，具体选哪一个？']
        self.assertEqual(normalize_scene(result)['readiness'],'needs_clarification')
        result['questions']=[];result['objects']=[]
        self.assertEqual(normalize_scene(result)['readiness'],'needs_clarification')

    def test_evidence_must_exist_and_match_time(self):
        window=make_plan(11)[0];frames=[{'ref':'w0f0','t':0}]
        result=mock_model(WINDOW_PROMPT,[{'text':json.dumps({'window':window})}])['result']
        self.assertEqual(len(normalize_window(result,window,frames)['issues']),1)
        for update in ({'evidence':['invented']},{'start':8,'end':9},{'start':-1},{'end':20}):
            bad=deepcopy(result);bad['issues'][0].update(update)
            with self.assertRaises(ValueError):normalize_window(bad,window,frames)

    def test_motion_excerpt_labels_sampling_and_missing_data(self):
        self.assertFalse(telemetry_excerpt(None,0,1)['available'])
        value=telemetry_excerpt(telemetry(1),0,1)
        self.assertEqual(value['source_samples_in_window'],51)
        self.assertEqual(len(value['samples']),20)
        self.assertEqual(value['samples'][-1]['t'],1)


class EpisodeWorkflowTests(unittest.TestCase):
    setUp=review_fixtures.ReviewWorkflowTests.setUp
    request=review_fixtures.ReviewWorkflowTests.request
    upload=review_fixtures.ReviewWorkflowTests.upload

    def setup_episode(self, duration=11):
        photo=self.upload();photo_path=f'/api/captures/{photo["id"]}'
        self.request(photo_path+'/task',TASK)
        photo=json.load(self.request(photo_path+'/scene',{'image':IMAGE}))
        query=urlencode({'name':'测试 episode.mp4','meta':json.dumps({'width':640,'height':480,'duration':duration,'decoded':True})})
        video=json.load(self.request('/api/captures/import?'+query,b'\x00\x00\x00\x14ftypisom\0\0\0\0',{'Content-Type':'application/octet-stream'},True))
        self.request(f'/api/captures/{video["id"]}/task',TASK)
        job=json.load(self.request(f'/api/captures/{video["id"]}/episodes',{'preflight_capture_id':photo['id'],'preflight_id':photo['preflights'][0]['id']}))
        return photo,video,job

    def frames(self,job,index):
        return {'index':index,'frames':[{'t':t,'image':IMAGE} for t in job['plan'][index]['times']]}

    @patch('episode.public_config',return_value={'ready':True})
    @patch('episode.request_json',side_effect=mock_model)
    def test_examples_use_persisted_results_and_require_both_local_assets(self,model,config):
        self.assertTrue(all(not c['available'] for c in json.load(self.request('/api/examples'))))
        photo,video,job=self.setup_episode(duration=3)
        mapping={'battery':{'capture_id':video['id'],'preflight_capture_id':photo['id'],
                            'outcome':'success','badcase_count':999,'manual_result':'old review',
                            'reviewed_episode_id':'000000000000','secret':'not public'}}
        index=self.store.inspection.root/'examples.json'
        index.write_text(json.dumps(mapping))
        pending=json.load(self.request('/api/examples'))[0]
        self.assertTrue(pending['available']);self.assertNotIn('outcome',pending)
        self.assertNotIn('secret',pending);self.assertNotIn('manual_result',pending)
        self.request(f'/api/episodes/{job["id"]}/window',self.frames(job,0))
        self.request(f'/api/episodes/{job["id"]}/finish',{})
        done=json.load(self.request('/api/examples'))[0]
        self.assertEqual(done['episode_id'],job['id']);self.assertEqual(done['outcome'],'uncertain')
        self.assertEqual(done['badcase_count'],1);self.assertNotIn('manual_result',done)
        mapping['battery']['reviewed_episode_id']=job['id'];index.write_text(json.dumps(mapping))
        self.assertEqual(json.load(self.request('/api/examples'))[0]['manual_result'],'old review')
        mapping['battery']['preflight_capture_id']='000000000000';index.write_text(json.dumps(mapping))
        self.assertFalse(json.load(self.request('/api/examples'))[0]['available'])

    @patch('episode.public_config',return_value={'ready':True})
    @patch('episode.request_json',side_effect=mock_model)
    def test_complete_workflow_inserts_badcases_once_and_exports_evidence(self, model, config):
        photo,video,job=self.setup_episode();eid=job['id'];path=f'/api/episodes/{eid}'
        with self.assertRaises(HTTPError) as exc:self.request(path+'/finish',{})
        self.assertEqual(exc.exception.code,400)
        self.request(path+'/window',self.frames(job,0))
        calls=model.call_count;self.request(path+'/window',self.frames(job,0))
        self.assertEqual(model.call_count,calls,'网络重试不重复付费调用')
        self.assertEqual(json.load(self.request('/api/badcases')),[],'部分视频不能冒充完整结论')
        self.assertEqual(len(EpisodeStore(self.store.inspection).read(eid)['windows']),1)
        self.request(path+'/window',self.frames(job,1))
        done=json.load(self.request(path+'/finish',{}))
        self.assertEqual(done['status'],'complete');self.assertEqual(len(done['badcases']),1)
        calls=model.call_count;self.request(path+'/finish',{})
        self.assertEqual(model.call_count,calls)
        cases=json.load(self.request('/api/badcases'));self.assertEqual(len(cases),1)
        self.assertEqual(cases[0]['status'],'pending')
        cid=cases[0]['id']
        self.request(f'/api/badcases/{cid}/review',{'status':'confirmed','reason':'人工核验目标未被带起，根因仍待测量'})
        self.request(f'/api/badcases/{cid}/review',{'status':'resolved','reason':'调整接近位姿后复采验证，记录关联试次'})
        reviewed=json.load(self.request('/api/badcases'))[0]
        self.assertEqual(len(reviewed['reviews']),2);self.assertEqual(reviewed['status'],'resolved')
        self.assertEqual(self.request(path+'/frames/w0f0').read(),png())
        with zipfile.ZipFile(io.BytesIO(self.request(f'/api/captures/{video["id"]}/export').read())) as archive:
            self.assertIn(f'episodes/{eid}/record.json',archive.namelist())
            self.assertIn(f'episodes/{eid}/frames/w0f0.png',archive.namelist())
            exported = json.loads(archive.read(f'episodes/{eid}/record.json'))
            preflight_image = archive.read(f'episodes/{eid}/'+exported['preflight_evidence_file'])
            self.assertEqual(hashlib.sha256(preflight_image).hexdigest(), exported['preflight']['image_sha256'])
            self.assertEqual(json.loads(archive.read('badcases.json'))[0]['status'],'resolved')
            manifest=json.loads(archive.read('manifest.json'))
            for name,entry in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),entry['sha256'])

    @patch('episode.public_config',return_value={'ready':True})
    @patch('episode.request_json',side_effect=mock_model)
    def test_bad_frame_coverage_or_invented_evidence_does_not_enter_library(self,model,config):
        _,_,job=self.setup_episode();path=f'/api/episodes/{job["id"]}'
        payload=self.frames(job,0);payload['frames'].pop()
        with self.assertRaises(HTTPError):self.request(path+'/window',payload)
        def invalid(prompt,content):
            result=mock_model(prompt,content);result['result']['issues'][0]['evidence']=['w99f0'];return result
        with patch('episode.request_json',side_effect=invalid):
            with self.assertRaises(HTTPError):self.request(path+'/window',self.frames(job,0))
        self.assertEqual(json.load(self.request(path))['windows'],[])
        self.assertEqual(json.load(self.request('/api/badcases')),[])
        rejected=json.load(self.request(path))['validation_failures']
        self.assertEqual(len(rejected),1)
        folder=self.store.episodes.path(job['id']).parent
        evidence=json.loads((folder/rejected[0]['file']).read_text())
        self.assertEqual(evidence['result']['issues'][0]['evidence'],['w99f0'])
        self.assertTrue((folder/rejected[0]['file']).parent.joinpath('frames/w0f0.png').exists())

    @patch('episode.public_config',return_value={'ready':True,'model':'model-a','host':'example.test'})
    @patch('episode.request_json',side_effect=mock_model)
    def test_model_change_cannot_mix_results_within_an_episode(self,model,config):
        _,_,job=self.setup_episode(duration=3)
        calls=model.call_count
        config.return_value={'ready':True,'model':'model-b','host':'example.test'}
        with self.assertRaises(HTTPError) as exc:
            self.request(f'/api/episodes/{job["id"]}/window',self.frames(job,0))
        self.assertEqual(exc.exception.code,400)
        self.assertEqual(model.call_count,calls)
        self.assertEqual(json.load(self.request(f'/api/episodes/{job["id"]}'))['windows'],[])

    @patch('episode.public_config',return_value={'ready':True})
    @patch('episode.request_json',side_effect=mock_model)
    def test_task_change_needs_matching_preflight_and_clean_episode_has_no_badcase(self,model,config):
        photo,video,job=self.setup_episode(duration=3)
        path=f'/api/captures/{video["id"]}'
        self.request(path+'/task',{**TASK,'goal':'改为拾取右侧物体'})
        with self.assertRaises(HTTPError):self.request(path+'/episodes',{'preflight_capture_id':photo['id'],'preflight_id':photo['preflights'][0]['id']})
        def clean(prompt,content):
            result=mock_model(prompt,content)
            if prompt==WINDOW_PROMPT:result['result']['issues']=[]
            else:result['result']['priority_issue_refs']=[]
            return result
        with patch('episode.request_json',side_effect=clean):
            self.request(f'/api/episodes/{job["id"]}/window',self.frames(job,0))
            self.request(f'/api/episodes/{job["id"]}/finish',{})
        self.assertEqual(json.load(self.request('/api/badcases')),[])


if __name__=='__main__':unittest.main(verbosity=2)
