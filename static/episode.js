'use strict';
const episodeState={captureId:null,dirty:false,busy:false,stop:false,job:null,photoOptions:[],jobs:[],ticket:0,cases:[]};
const outcomeLabels={success:'任务达成（模型判断）',failure:'任务未达成（模型判断）',uncertain:'结果待确认'};
const caseLabels={pending:'待复核',confirmed:'已确认',resolved:'已解决',dismissed:'已排除'};
const listHTML=items=>items?.length?`<ul>${items.map(x=>`<li>${safe(x)}</li>`).join('')}</ul>`:'<p class="helper">未提供；需要结合证据补充。</p>';

window.renderEpisodeWorkspace=function(){
  const r=reviewState.capture;if(!r)return;
  const changed=episodeState.captureId!==r.id;
  if(changed){
    episodeState.captureId=r.id;episodeState.dirty=false;episodeState.job=null;
    $('task-goal').value=r.task?.goal||'';$('task-criteria').value=r.task?.success_criteria||'';
    $('episode-report').innerHTML='';$('episode-progress').textContent='先关联采集前分析，再开始完整视频复核。';
    refreshEpisodeJobs();
  }
  $('preflight-link').hidden=r.kind!=='video';$('analyze-scene').hidden=r.kind!=='image';
  $('task-notice').textContent=episodeState.dirty?'任务已修改，请先保存。':r.kind==='image'?'保存任务后分析这张采集前照片。输出目标物体、环境、采集注意点和待澄清问题。':'选择与本次视频对应的采集前照片分析，点击“沿用这次任务”，再复核完整 Episode。';
  const selected=$('preflight-select').value;
  episodeState.photoOptions=reviewState.captures.flatMap(c=>(c.preflights||[]).filter(p=>p.result.readiness==='ready').map(p=>({captureId:c.id,name:c.name,analysis:p})));
  $('preflight-select').innerHTML='<option value="">请选择前置照片分析</option>'+episodeState.photoOptions.map(p=>`<option value="${p.captureId}/${p.analysis.id}">${safe(p.name)} · ${safe(p.analysis.result.target_description.slice(0,60))}</option>`).join('');
  if(episodeState.photoOptions.some(p=>`${p.captureId}/${p.analysis.id}`===selected))$('preflight-select').value=selected;
  const preflight=r.preflights?.at(-1);
  $('preflight-output').innerHTML=r.kind==='image'&&preflight?sceneMarkup(preflight):'';
  updateEpisodeButtons();
};
function sceneMarkup(p){
  const r=p.result;
  return `<article class="scene-result"><div class="quality-verdict"><span class="quality-badge ${r.readiness==='ready'?'usable':'review'}">${r.readiness==='ready'?'目标已明确':'需要澄清目标'}</span><span>${safe(p.model)} · ${safe(dateText(p.at))}</span></div><p>${safe(r.summary)}</p><p><b>目标：</b>${safe(r.target_description||'尚未明确')}</p><div class="episode-grid"><div><h3>物体与表面</h3>${r.objects.map(o=>`<div class="object-observation"><b>${safe(o.name)}</b> · ${safe(o.position)}<p>${safe(o.visible_features)}</p><p>材质推测：${safe(o.material_hypothesis)}</p>${listHTML(o.grasp_considerations)}</div>`).join('')}</div><div><h3>环境观察</h3>${listHTML(r.environment)}<h3>采集注意点</h3>${listHTML(r.capture_plan)}${r.questions.length?`<h3>先澄清这些问题</h3>${listHTML(r.questions)}`:''}</div></div><details><summary>分析任务与判断边界</summary><p>${safe(p.task.goal)} / ${safe(p.task.success_criteria)}</p>${listHTML(r.limitations)}</details></article>`;
}
window.updateEpisodeButtons=function(){
  const r=reviewState.capture, ready=reviewState.config?.ready;
  $('analyze-scene').disabled=!r||r.kind!=='image'||!ready||!reviewState.mediaReady||reviewState.analyzing||episodeState.busy;
  $('start-episode').disabled=!r||r.kind!=='video'||!ready||episodeState.busy||reviewState.analyzing;
  $('resume-episode').hidden=!episodeState.job||episodeState.job.status==='complete'||episodeState.busy;
  $('resume-episode').disabled=!ready||reviewState.analyzing;
  $('pause-episode').hidden=!episodeState.busy||!episodeState.job;
  for(const id of ['capture-select','import-capture','save-task','copy-preflight-task','preflight-select','task-goal','task-criteria','episode-history'])$(id).disabled=episodeState.busy;
  document.querySelectorAll('[data-example-capture]').forEach(button=>button.disabled=episodeState.busy);
};
function setEpisodeBusy(value){episodeState.busy=value;reviewState.analyzing=value;renderVisionConfig();updateEpisodeButtons();}
for(const id of ['task-goal','task-criteria'])$(id).addEventListener('input',()=>{episodeState.dirty=true;$('task-notice').textContent='任务已修改，请先保存。';});
async function saveTask(){
  const r=reviewState.capture;if(!r)return;
  const result=await api(`/api/captures/${r.id}/task`,{goal:$('task-goal').value,success_criteria:$('task-criteria').value});
  if(reviewState.capture?.id===r.id){episodeState.dirty=false;updateCaptureRecord(result);}
}
$('save-task').addEventListener('click',()=>buttonTask('save-task',async()=>{await saveTask();toast('任务与成功标准已保存。');}));
$('copy-preflight-task').addEventListener('click',()=>buttonTask('copy-preflight-task',async()=>{
  const selected=episodeState.photoOptions.find(p=>`${p.captureId}/${p.analysis.id}`===$('preflight-select').value);
  if(!selected)throw new Error('请先选择一条目标已明确的照片分析。');
  $('task-goal').value=selected.analysis.task.goal;$('task-criteria').value=selected.analysis.task.success_criteria;
  episodeState.dirty=true;await saveTask();toast('已沿用前置分析的任务和成功标准。');
}));
function canvasImage(source,width,height,maxEdge=1024){
  if(!width||!height)throw new Error('画面尚未解码。');
  const canvas=document.createElement('canvas'),scale=Math.min(1,maxEdge/Math.max(width,height));
  canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);
  canvas.getContext('2d').drawImage(source,0,0,canvas.width,canvas.height);
  return canvas.toDataURL('image/jpeg',.8);
}
$('analyze-scene').addEventListener('click',async()=>{
  if(episodeState.dirty){toast('请先保存任务。');return;}
  const r=reviewState.capture;if(!r||r.kind!=='image')return;
  setEpisodeBusy(true);$('task-notice').textContent='正在分析目标物体与环境…';
  try{
    const img=$('capture-image');const image=canvasImage(img,img.naturalWidth,img.naturalHeight);
    const result=await api(`/api/captures/${r.id}/scene`,{image});updateCaptureRecord(result);toast('采集前分析已保存，可关联到完整视频。');
  }catch(e){$('task-notice').textContent=`分析未完成：${e.message}`;toast(e.message);}
  finally{setEpisodeBusy(false);}
});

async function refreshEpisodeJobs(selectId){
  const rid=reviewState.capture?.id,ticket=++episodeState.ticket;if(!rid)return;
  try{
    const jobs=await api(`/api/episodes?capture_id=${rid}`);
    if(ticket!==episodeState.ticket||rid!==reviewState.capture?.id)return;
    episodeState.jobs=jobs;
    $('episode-history').innerHTML=jobs.length?jobs.map(j=>`<option value="${j.id}">${safe(dateText(j.created))} · ${j.status==='complete'?'已完成':`${j.completed_windows}/${j.total_windows} 段`}</option>`).join(''):'<option value="">暂无复核</option>';
    if(jobs.length)await loadEpisode(selectId||jobs[0].id);
    else {episodeState.job=null;updateEpisodeButtons();}
  }catch(e){$('episode-progress').textContent=e.message;}
}
async function loadEpisode(id){
  const ticket=++episodeState.ticket;
  const job=await api(`/api/episodes/${id}`);
  if(ticket!==episodeState.ticket||job.capture_id!==reviewState.capture?.id)return;
  episodeState.job=job;$('episode-history').value=id;renderEpisodeReport();updateEpisodeButtons();
}
$('episode-history').addEventListener('change',e=>{if(e.target.value)loadEpisode(e.target.value).catch(e=>toast(e.message));});
function renderEpisodeReport(){
  const j=episodeState.job;if(!j)return;
  const count=j.windows.reduce((n,w)=>n+w.frames.length,0);
  $('episode-progress').textContent=j.status==='complete'?`全程复核已完成 · ${j.windows.length} 段 / ${count} 帧 · ${j.badcases.length} 条问题自动入库`:`已保存 ${j.windows.length} / ${j.plan.length} 段。完成全部窗口和总评后才自动入库。`;
  const final=j.final?.result;
  if(j.validation_failures?.length)$('episode-progress').textContent+=` · ${j.validation_failures.length} 次响应未通过证据校验，详情保留在导出包`;
  $('episode-report').innerHTML=`<div class="episode-result"><p class="helper">本次任务：${safe(j.task.goal)}<br>成功标准：${safe(j.task.success_criteria)}<br>${safe(j.coverage_note)}</p>${final?`<h3>${safe(outcomeLabels[final.outcome])}</h3><p>${safe(final.summary)}</p><p>${safe(final.reason)}</p><h3>建议如何调整与验证</h3>${listHTML(final.adjustment_plan)}<details><summary>证据与判断边界</summary>${listHTML(final.limitations)}</details>`:''}<div class="stage-timeline">${j.windows.map(w=>`<details ${j.windows.length===1?'open':''}><summary>${fmt(j.plan[w.index].start,1)}–${fmt(j.plan[w.index].end,1)} s · ${safe(w.result.summary.slice(0,90))}</summary>${w.result.stages.map(s=>`<p><button class="time-link" data-jump="${s.start}">${fmt(s.start,2)} s ↗</button><b>${safe(s.stage)}</b>：${safe(s.observation)}</p>`).join('')}${w.result.issues.map(i=>`<div class="episode-issue"><b>${safe(i.stage)} · ${safe(i.category)}</b><p>观察：${safe(i.observed_problem)}</p><p>原因假设：</p>${listHTML(i.cause_hypotheses)}<p>缺少证据：</p>${listHTML(i.missing_evidence)}<p>调整与验证：</p>${listHTML(i.adjustments)}<div class="evidence-thumbnails">${i.evidence.slice(0,4).map(ref=>`<img src="/api/episodes/${j.id}/frames/${ref}" alt="证据 ${ref}" loading="lazy">`).join('')}</div></div>`).join('')}</details>`).join('')}</div></div>`;
  bindIssueTimes($('episode-report'),seekCapture);
}
function mediaReady(video){
  if(video.readyState>=2)return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const cleanup=()=>{clearTimeout(timer);video.removeEventListener('loadeddata',done);video.removeEventListener('error',fail);};
    const done=()=>{cleanup();resolve();},fail=()=>{cleanup();reject(new Error('无法解码视频，请换用 MP4/H.264。'));};
    const timer=setTimeout(()=>{cleanup();reject(new Error('读取视频超时。'));},15000);
    video.addEventListener('loadeddata',done);video.addEventListener('error',fail);
  });
}
async function frameAtTime(video,t){
  if(Math.abs(video.currentTime-t)>.0001){
    await new Promise((resolve,reject)=>{
      const done=()=>{clearTimeout(timer);video.removeEventListener('seeked',done);resolve();};
      const timer=setTimeout(()=>{video.removeEventListener('seeked',done);reject(new Error(`定位 ${t} 秒超时，当前窗口未提交。`));},10000);
      video.addEventListener('seeked',done,{once:true});video.currentTime=t;
    });
  }
  return {t:video.currentTime,image:canvasImage(video,video.videoWidth,video.videoHeight,768)};
}
async function runEpisode(job){
  episodeState.job=job;episodeState.stop=false;setEpisodeBusy(true);
  const video=document.createElement('video');video.preload='auto';video.muted=true;video.src=`/api/captures/${job.capture_id}/media`;
  try{
    await mediaReady(video);
    for(let index=job.windows.length;index<job.plan.length;index++){
      if(episodeState.stop)break;
      const plan=job.plan[index],frames=[];
      for(let n=0;n<plan.times.length;n++){
        if(episodeState.stop)break;
        $('episode-progress').textContent=`第 ${index+1}/${job.plan.length} 段 · 正在读取画面 ${n+1}/${plan.times.length}`;
        frames.push(await frameAtTime(video,plan.times[n]));
      }
      if(episodeState.stop)break;
      $('episode-progress').textContent=`第 ${index+1}/${job.plan.length} 段 · 模型正在复核 ${fmt(plan.start,1)}–${fmt(plan.end,1)} 秒`;
      job=await api(`/api/episodes/${job.id}/window`,{index,frames});episodeState.job=job;renderEpisodeReport();
    }
    if(!episodeState.stop){
      $('episode-progress').textContent='所有时间窗口已覆盖，正在综合完整任务并整理 Badcase…';
      job=await api(`/api/episodes/${job.id}/finish`,{});episodeState.job=job;renderEpisodeReport();
      toast(`复核完成，${job.badcases.length} 条问题已自动进入 Badcase 集。`);
    }else{$('episode-progress').textContent=`已暂停，保留 ${job.windows.length}/${job.plan.length} 段，可继续。尚未完成全程，不生成完整报告。`;}
    await refreshEpisodeJobs(job.id);
    window.refreshExamples?.();
  }catch(e){$('episode-progress').textContent=`复核未完成：${e.message} 已完成窗口保留，可点击“继续复核”。`;toast(e.message);}
  finally{video.pause();video.removeAttribute('src');video.load();setEpisodeBusy(false);}
}
$('start-episode').addEventListener('click',async()=>{
  if(episodeState.dirty){toast('请先保存任务。');return;}
  const selected=episodeState.photoOptions.find(p=>`${p.captureId}/${p.analysis.id}`===$('preflight-select').value);
  if(!selected){toast('请先选择对应的采集前照片分析。');return;}
  setEpisodeBusy(true);
  try{const job=await api(`/api/captures/${reviewState.capture.id}/episodes`,{preflight_capture_id:selected.captureId,preflight_id:selected.analysis.id});await runEpisode(job);}
  catch(e){toast(e.message);$('episode-progress').textContent=e.message;}
  finally{setEpisodeBusy(false);}
});
$('resume-episode').addEventListener('click',()=>{if(episodeState.job)runEpisode(episodeState.job);});
$('pause-episode').addEventListener('click',()=>{episodeState.stop=true;$('episode-progress').textContent='正在暂停；如当前请求已发出，会先保存这一段的结果。';});

window.refreshBadcases=async function(){
  try{episodeState.cases=await api('/api/badcases');renderBadcases();}
  catch(e){$('badcase-list').textContent=`读取失败：${e.message}`;}
};
function renderBadcases(){
  const filter=$('badcase-filter').value,cases=episodeState.cases.filter(c=>filter==='all'||c.status===filter);
  $('badcase-count').textContent=`共 ${episodeState.cases.length} 条 · 当前显示 ${cases.length} 条`;
  $('badcase-list').innerHTML=cases.length?cases.map(c=>`<article class="panel badcase-card" data-case="${c.id}"><div class="panel-heading"><h2>${safe(c.stage)} · ${safe(c.category)}</h2><span class="quality-badge ${c.status==='resolved'?'usable':'review'}">${safe(caseLabels[c.status])}</span></div><div class="padded"><p class="helper">${safe(c.capture_name)} · ${fmt(c.start,2)}–${fmt(c.end,2)} s · ${safe(c.model)} · 模型把握未经校准</p><p><b>任务：</b>${safe(c.task.goal)}</p><p><b>观察到的问题：</b>${safe(c.observed_problem)}</p><div class="episode-grid"><div><h3>可能原因（待验证）</h3>${listHTML(c.cause_hypotheses)}<h3>还缺什么证据</h3>${listHTML(c.missing_evidence)}</div><div><h3>如何调整与复测</h3>${listHTML(c.adjustments)}</div></div><div class="evidence-thumbnails">${c.evidence.slice(0,4).map(ref=>`<img src="/api/episodes/${c.episode_id}/frames/${ref}" alt="问题画面 ${ref}" loading="lazy">`).join('')}</div><button class="button secondary open-case">回到问题时刻</button><details class="manual-review"><summary>人工确认与处理记录</summary><label>状态<select class="case-status">${Object.entries(caseLabels).map(([k,v])=>`<option value="${k}" ${k===c.status?'selected':''}>${v}</option>`).join('')}</select></label><textarea class="case-reason" maxlength="1000" aria-label="Badcase 复核依据" placeholder="写明核验依据；标记已解决时说明调整和复测结果"></textarea><button class="button secondary save-case">保存处理记录</button><div class="decision-history">${c.reviews.slice().reverse().map(r=>`<p>${safe(caseLabels[r.status])} · ${safe(dateText(r.at))}<br>${safe(r.reason)}</p>`).join('')||'<p>尚无人工记录。自动入库不代表根因已确认。</p>'}</div></details></div></article>`).join(''):'<div class="panel capture-empty"><h2>当前没有问题样本</h2><p class="helper">完整 Episode 复核发现问题后自动入库。成功且未发现异常的记录不会被强行归为 Badcase。</p></div>';
  $('badcase-list').querySelectorAll('[data-case]').forEach(el=>{
    const c=cases.find(c=>c.id===el.dataset.case);
    el.querySelector('.open-case').addEventListener('click',async()=>{
      try{showView('captures');await refreshCaptures();await loadCapture(c.capture_id);await mediaReady($('capture-video'));await refreshEpisodeJobs(c.episode_id);seekCapture(c.start);$('capture-video').scrollIntoView({block:'center'});}catch(e){toast(e.message);}
    });
    el.querySelector('.save-case').addEventListener('click',async()=>{
      const button=el.querySelector('.save-case');button.disabled=true;
      try{await api(`/api/badcases/${c.id}/review`,{status:el.querySelector('.case-status').value,reason:el.querySelector('.case-reason').value});await refreshBadcases();toast('Badcase 处理记录已保存。');}catch(e){toast(e.message);}finally{button.disabled=false;}
    });
  });
}
$('badcase-filter').addEventListener('change',renderBadcases);
$('export-badcases').addEventListener('click',()=>buttonTask('export-badcases',()=>downloadPackage('/api/badcases/export','touchbench-badcases.json')));

window.refreshExamples=async function(){
  try{
    const cases=await api('/api/examples');
    $('example-cases').innerHTML=cases.map(c=>`<article class="example-card"><div class="example-preview">${c.available?`<img src="/api/captures/${c.preflight_capture_id}/media" alt="${safe(c.title)}的前置首帧" loading="lazy">`:''}</div><div class="example-body"><span class="helper">${safe(c.object_class)} · ${fmt(c.duration,2)} 秒</span><h3>${safe(c.title)}</h3><p>${safe(c.focus)}</p><p class="helper">${c.outcome?`${safe(outcomeLabels[c.outcome])} · ${c.badcase_count} 条问题`:c.available?'素材已导入，等待分析':'本机尚未导入'}${c.manual_result?`<br>核验：${safe(c.manual_result)}`:''}</p><div class="actions">${c.available?`<button class="button secondary" data-example-capture="${c.capture_id}" data-example-preflight="${c.preflight_capture_id}" data-example-episode="${c.episode_id||''}">查看视频复核</button><button class="link-button" data-example-capture="${c.preflight_capture_id}">看前置分析</button>`:''}</div><a class="example-source" href="${safe(c.source_page)}" target="_blank" rel="noreferrer">OpenVLA 原始来源 · ${c.source_speed} 倍演示</a></div></article>`).join('');
    $('example-cases').querySelectorAll('[data-example-capture]').forEach(button=>button.addEventListener('click',async()=>{
      if(episodeState.busy||reviewState.analyzing){toast('请等当前分析完成或暂停后再切换案例。');return;}
      try{
        await loadCapture(button.dataset.exampleCapture);
        if(button.dataset.exampleEpisode)await refreshEpisodeJobs(button.dataset.exampleEpisode);
        if(button.dataset.examplePreflight){
          const option=episodeState.photoOptions.find(p=>p.captureId===button.dataset.examplePreflight);
          if(option)$('preflight-select').value=`${option.captureId}/${option.analysis.id}`;
        }
        captureNotice('公开案例：首帧用于前置分析；按发布视频的时间复核。查看已有结果不会再次调用模型。');
        $('capture-workspace').scrollIntoView({block:'start'});
      }catch(e){toast(e.message);}
    }));
    updateEpisodeButtons();
  }catch(e){$('example-cases').textContent=`案例读取失败：${e.message}`;}
};
