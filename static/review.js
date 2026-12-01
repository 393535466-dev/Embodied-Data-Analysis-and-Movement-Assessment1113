'use strict';

// Review records are separate from immutable simulation attempts and original media.
const reviewState = {quality:null, qualityTicket:0, capture:null, captures:[], captureTicket:0,
  config:null, mediaReady:false, analyzing:false, settingsDirty:false};
const reviewLabels = {usable:'可用', review:'待复核', recapture:'需补采', auto:'采用规则建议'};
const safe = escapeHTML;
const dateText = value => new Date(value).toLocaleString('zh-CN');

function qualityMarkup(q) {
  if (!q) return '<p class="empty-text">等待检查。</p>';
  return `<div class="quality-verdict"><span class="quality-badge ${q.effective_status}">${safe(q.effective_label)}</span><span>${safe(q.decision_source)} · 规则初筛：${safe(q.label)}</span></div>
    <p>${safe(q.usage)}</p>${q.decision && q.decision.status !== 'auto' ? `<p class="review-reason">人工依据：${safe(q.decision.reason)}</p>` : ''}
    ${q.decision_stale ? '<p class="review-warning">用途或检查结果已变化，旧复核只保留为历史。请重新确认。</p>' : ''}
    ${q.issues.length ? `<ul class="issue-list">${q.issues.map(i=>`<li><b>${safe(i.message)}</b>${i.t!==null?`<button class="time-link" data-jump="${i.t}">${fmt(i.t,3)} s ↗</button>`:''}<p>${safe(i.action)}</p></li>`).join('')}</ul>` : '<p class="helper">当前规则未发现缺项。是否满足具体训练任务，仍需按任务验收。</p>'}`;
}
function renderHistory(element, entries) {
  element.innerHTML = entries.length ? entries.slice().reverse().map(d=>`<p><b>${safe(reviewLabels[d.status])}</b> · ${safe(dateText(d.at))}<br>${safe(d.reason)}</p>`).join('') : '<p class="helper">尚无人工复核记录。</p>';
}
function renderBookmarks(element, entries, seek) {
  element.innerHTML = entries.length ? entries.slice().sort((a,b)=>a.t-b.t).map(b=>`<button class="bookmark" data-bookmark="${b.t}"><time>${fmt(b.t,3)} s</time><span>${safe(b.note)}</span></button>`).join('') : '<p class="helper">保存后可点击标记，回到同一时刻。</p>';
  element.querySelectorAll('[data-bookmark]').forEach(b=>b.addEventListener('click',()=>seek(Number(b.dataset.bookmark))));
}
function bindIssueTimes(element, seek) {
  element.querySelectorAll('[data-jump]').forEach(b=>b.addEventListener('click',()=>seek(Number(b.dataset.jump))));
}
function downloadBlob(blob, name) {
  const url=URL.createObjectURL(blob), a=document.createElement('a');
  a.href=url; a.download=name; a.click(); setTimeout(()=>URL.revokeObjectURL(url),10000);
}
async function downloadPackage(path, name) {
  const response=await fetch(path);
  if(!response.ok){const value=await response.json();throw new Error(value.error||'导出失败');}
  downloadBlob(await response.blob(),name);
}
async function buttonTask(id, task) {
  const button=$(id); button.disabled=true;
  try {await task();} catch(e) {toast(e.message);} finally {button.disabled=false;}
}

function seekSimulation(value) {
  if(!Number.isFinite(value)||value<0||value>state.duration){toast(`时间须在 0 至 ${fmt(state.duration,3)} 秒之间。`);return;}
  setPlay(false); state.time=value; updateReplay(); $('seek-time').value=fmt(value,3);
}
function selectedQuality() {
  if(reviewState.quality?.run_id!==state.job?.id || reviewState.quality?.purpose!==$('quality-purpose').value)return null;
  return reviewState.quality.rows.find(r=>r.scene_id===state.scene&&r.policy===$('quality-policy').value);
}
window.refreshSimulationQuality = async function() {
  const id=state.job?.id, purpose=$('quality-purpose').value, ticket=++reviewState.qualityTicket;
  if(!id)return;
  reviewState.quality=null; renderSimulationReview(); $('quality-summary').textContent='正在检查原始轨迹…';
  try {
    const data=await api(`/api/runs/${id}/quality?purpose=${purpose}`);
    if(ticket!==reviewState.qualityTicket||state.job?.id!==id)return;
    reviewState.quality=data; renderSimulationReview();
  } catch(e) {if(ticket===reviewState.qualityTicket)$('quality-summary').textContent=`检查未完成：${e.message}`;}
};
window.renderSimulationReview = function() {
  const data=reviewState.quality, row=selectedQuality(), trial=state.pair[$('quality-policy').value];
  const valid=data?.run_id===state.job?.id&&data?.purpose===$('quality-purpose').value;
  $('export-recollection').disabled=!valid;
  $('sim-save-bookmark').disabled=$('sim-save-decision').disabled=!row||!trial;
  $('seek-time').max=state.duration; $('seek-time').value=fmt(state.time,3);
  ['seek-button','previous-frame','next-frame'].forEach(id=>$(id).disabled=!state.duration);
  $('sim-quality-detail').innerHTML=qualityMarkup(row?.quality);
  bindIssueTimes($('sim-quality-detail'),seekSimulation);
  renderBookmarks($('sim-bookmarks'),row?.annotations.bookmarks||[],seekSimulation);
  renderHistory($('sim-decision-history'),row?.annotations.decisions||[]);
  if(!valid){$('recollection-list').innerHTML='<p class="empty-text">等待检查。</p>';return;}
  const c=data.counts;
  $('quality-summary').textContent=`${data.rows.length} 个试次 · 可用 ${c.usable} · 待复核 ${c.review} · 需补采 ${c.recapture}`;
  const pending=data.rows.filter(r=>r.quality.effective_status!=='usable');
  $('recollection-list').innerHTML=pending.length?pending.map(r=>`<button class="recollection-item" data-slot="${safe(r.slot)}"><span><b>${safe(r.scene_id)} · ${safe(policyNames[r.policy])}</b><span class="quality-badge ${r.quality.effective_status}">${safe(r.quality.effective_label)}</span></span><p>${safe(r.quality.decision?.status!=='auto'&&r.quality.decision?r.quality.decision.reason:r.quality.issues[0]?.message||'请人工复核')}</p></button>`).join(''):'<p class="empty-text">当前用途下没有待处理项。完整的失败轨迹仍保留。</p>';
  $('recollection-list').querySelectorAll('[data-slot]').forEach(b=>b.addEventListener('click',async()=>{
    const item=data.rows.find(r=>r.slot===b.dataset.slot);
    $('quality-policy').value=$('event-policy').value=item.policy;
    await loadScene(item.scene_id);
    const t=item.quality.issues.find(i=>i.t!==null)?.t;
    if(t!==undefined&&t<=state.duration)seekSimulation(t);
    $('replay-title').scrollIntoView({block:'start',behavior:'smooth'});
  }));
};
$('seek-button').addEventListener('click',()=>seekSimulation(Number($('seek-time').value)));
$('seek-time').addEventListener('keydown',e=>{if(e.key==='Enter')seekSimulation(Number(e.target.value));});
for(const [id,direction] of [['previous-frame',-1],['next-frame',1]])$(id).addEventListener('click',()=>{
  const times=[...new Set((state.pair[$('quality-policy').value]?.frames||[]).map(f=>f.t))].sort((a,b)=>a-b);
  const t=direction<0?times.filter(t=>t<state.time-1e-6).at(-1):times.find(t=>t>state.time+1e-6);
  if(t!==undefined)seekSimulation(t);
});
$('refresh-quality').addEventListener('click',refreshSimulationQuality);
$('quality-purpose').addEventListener('change',refreshSimulationQuality);
$('quality-policy').addEventListener('change',()=>{$('event-policy').value=$('quality-policy').value;state.dirty=false;renderEvents();renderSimulationReview();});
$('event-policy').addEventListener('change',()=>{$('quality-policy').value=$('event-policy').value;renderSimulationReview();});
async function annotateSimulation(payload) {
  const row=selectedQuality(); if(!row)return;
  const runId=state.job.id, purpose=$('quality-purpose').value;
  const value=await api(`/api/runs/${runId}/inspection`,{slot:row.slot,purpose,...payload});
  if(state.job?.id===runId&&$('quality-purpose').value===purpose){reviewState.quality=value;renderSimulationReview();}
}
$('sim-save-bookmark').addEventListener('click',()=>buttonTask('sim-save-bookmark',async()=>{
  await annotateSimulation({kind:'bookmark',t:state.time,note:$('sim-bookmark-note').value});
  $('sim-bookmark-note').value='';toast('定点已保存，重新打开实验仍可回看。');
}));
$('sim-save-decision').addEventListener('click',()=>buttonTask('sim-save-decision',async()=>{
  await annotateSimulation({kind:'decision',status:$('sim-decision').value,reason:$('sim-reason').value});
  $('sim-reason').value='';toast('复核已保存，原始规则判断保持可追溯。');
}));
$('export-recollection').addEventListener('click',()=>{
  const data=reviewState.quality;if(!data)return;
  // Prefix spreadsheet formula characters before quoting user-entered review text.
  const cell=v=>'"'+String(v??'').replace(/^[=+@-]/,"'$&").replace(/"/g,'""')+'"';
  const rows=[['试次','结论','来源','时间/秒','问题或依据','处理建议']];
  data.rows.filter(r=>r.quality.effective_status!=='usable').forEach(r=>{
    const q=r.quality;
    const items=q.decision&&q.decision.status!=='auto'?[{t:null,message:q.decision.reason,action:'按人工复核意见处理'}]:q.issues;
    items.forEach(i=>rows.push([r.slot,q.effective_label,q.decision_source,i.t,i.message,i.action]));
  });
  downloadBlob(new Blob(['\ufeff'+rows.map(r=>r.map(cell).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}),`补采清单-${data.run_id}-${data.purpose}.csv`);
});

function captureNotice(message, error=false) {
  $('capture-notice').textContent=message; $('capture-notice').classList.toggle('review-warning',error);
}
function renderCaptureSelector() {
  $('capture-select').innerHTML=reviewState.captures.map(r=>`<option value="${r.id}">${safe(r.name)} · ${safe(r.quality.effective_label)}</option>`).join('');
  if(reviewState.capture)$('capture-select').value=reviewState.capture.id;
}
function updateCaptureRecord(record) {
  if(reviewState.capture?.id!==record.id)return;
  reviewState.capture=record;
  const item=reviewState.captures.find(r=>r.id===record.id);if(item)Object.assign(item,record);
  renderCaptureSelector();renderCaptureReview();
}
window.refreshCaptures = async function() {
  try {
    const [records,config]=await Promise.all([api('/api/captures'),api('/api/vision/config')]);
    reviewState.captures=records;reviewState.config=config;renderCaptureSelector();
    window.refreshExamples?.();
    $('capture-empty').hidden=!!records.length;$('capture-workspace').hidden=!records.length;
    if(records.length&&!reviewState.capture)await loadCapture(records[0].id);
    else {renderVisionConfig();window.renderEpisodeWorkspace?.();}
  } catch(e) {captureNotice(e.message,true);}
};
async function loadCapture(id) {
  const ticket=++reviewState.captureTicket;reviewState.mediaReady=false;renderVisionConfig();
  $('capture-video').pause();
  try {
    const record=await api(`/api/captures/${id}`);if(ticket!==reviewState.captureTicket)return;
    reviewState.capture=record;reviewState.settingsDirty=false;
    $('capture-empty').hidden=true;$('capture-workspace').hidden=false;
    $('capture-select').value=id;$('capture-name').textContent=record.name;
    $('capture-type').textContent=record.kind==='video'?'视频':'图片';
    $('capture-meta').textContent=`${record.media.width} × ${record.media.height} · ${fmt(record.bytes/1024/1024)} MB${record.kind==='video'?` · ${fmt(record.media.duration,3)} 秒`:''} · 原始素材保存在本机`;
    const video=$('capture-video'),image=$('capture-image'),isVideo=record.kind==='video';
    video.hidden=!isVideo;image.hidden=isVideo;
    video.removeAttribute('src');image.removeAttribute('src');
    (isVideo?video:image).src=record.media_url;
    $('capture-time').value=0;$('capture-time').max=record.media.duration;
    ['capture-time','capture-seek','capture-back','capture-forward'].forEach(id=>$(id).disabled=!isVideo);
    $('capture-purpose').value=record.purpose;$('capture-target').value=record.target;
    ['visibility','sharpness','lighting'].forEach(k=>$(`check-${k}`).value=record.visual_checks[k]||'unknown');
    $('import-telemetry').disabled=!isVideo;$('capture-reason').value='';$('capture-bookmark-note').value='';
    renderCaptureReview();renderVisionConfig();
  }catch(e){captureNotice(e.message,true);}
}
function currentCaptureTime(){return reviewState.capture?.kind==='video'?$('capture-video').currentTime:0;}
function seekCapture(value) {
  const r=reviewState.capture;if(!r)return;
  if(!Number.isFinite(value)||value<0||value>r.media.duration){toast(`时间须在 0 至 ${fmt(r.media.duration,3)} 秒之间。`);return;}
  if(r.kind==='video'){$('capture-video').pause();$('capture-video').currentTime=value;}
  $('capture-time').value=fmt(value,3);
}
function renderCaptureReview() {
  const r=reviewState.capture;if(!r)return;
  $('capture-quality-detail').innerHTML=qualityMarkup(r.quality);bindIssueTimes($('capture-quality-detail'),seekCapture);
  renderBookmarks($('capture-bookmarks'),r.bookmarks,seekCapture);
  renderHistory($('capture-decision-history'),r.decisions);
  $('telemetry-status').textContent=r.telemetry_summary?`已关联 ${r.telemetry_summary.samples} 条动作与状态记录；系统检查结构、连续性与首尾覆盖。${r.telemetry_history?.length>1?`已保留 ${r.telemetry_history.length} 个导入版本。`:''}`:'尚未关联动作与状态记录。视觉复核可以单独进行，动作数据候选需要同步记录。';
  renderVisionResults();window.renderEpisodeWorkspace?.();
}
function renderVisionConfig() {
  const config=reviewState.config;
  $('vision-config').textContent=config?.ready?`已配置 ${config.host} / ${config.model}。点击分析会向该服务商发送当前画面。`:'尚未配置模型。在项目 .env 中填写接口地址、视觉模型名称和密钥，返回本页后自动读取。密钥只由本机服务端使用。';
  $('analyze-frame').disabled=!config?.ready||!reviewState.mediaReady||reviewState.analyzing;
  $('analyze-frame').textContent=reviewState.analyzing?'正在分析画面…':'发送当前画面并分析';window.updateEpisodeButtons?.();
}
function renderVisionResults() {
  const record=reviewState.capture, entries=record?.analyses||[];
  const confidence={high:'较高',medium:'中等',low:'较低'};
  $('vision-results').innerHTML=entries.length?entries.slice().reverse().map(a=>{
    const r=a.result;
    return `<article class="vision-entry"><div class="vision-evidence"><img src="/api/captures/${record.id}/frames/${a.id}" alt="分析时发送的 ${fmt(a.t,3)} 秒画面" loading="lazy"><button class="time-link" data-jump="${a.t}">回到 ${fmt(a.t,3)} s ↗</button><p class="helper">${safe(a.model)} · ${safe(dateText(a.at))}</p></div><div class="vision-description"><p class="vision-summary">${safe(r.summary)}</p>${r.objects.map(o=>`<div class="object-observation"><h3>${safe(o.name)}</h3><p><b>可见纹理：</b>${safe(o.visible_texture)}</p><p><b>画面依据：</b>${safe(o.evidence)}</p><p><b>材质推测：</b>${safe(o.material_hypothesis)}</p><p class="helper">模型自述把握：${safe(confidence[o.confidence]||'未说明')}（未经校准）</p></div>`).join('')}${[['画面问题',r.capture_issues],['建议补拍',r.suggested_capture],['判断边界',r.limitations]].map(([label,items])=>items?.length?`<div class="analysis-list"><b>${label}</b><ul>${items.map(item=>`<li>${safe(item)}</li>`).join('')}</ul></div>`:'').join('')}</div></article>`;
  }).join(''):'<p class="empty-text">还没有分析记录。配置模型后，停在想看的时刻再分析；系统不会生成模拟识别结果。</p>';
  bindIssueTimes($('vision-results'),seekCapture);
}
async function saveCaptureSettings() {
  const id=reviewState.capture?.id;if(!id)return;
  const record=await api(`/api/captures/${id}/settings`,{purpose:$('capture-purpose').value,target:$('capture-target').value,
    visual_checks:Object.fromEntries(['visibility','sharpness','lighting'].map(k=>[k,$(`check-${k}`).value]))});
  if(reviewState.capture?.id===id){reviewState.settingsDirty=false;updateCaptureRecord(record);}
}
async function changeCapture(action,payload) {
  const id=reviewState.capture?.id;if(!id)return;
  const record=await api(`/api/captures/${id}/${action}`,payload);updateCaptureRecord(record);
}
['capture-purpose','capture-target','check-visibility','check-sharpness','check-lighting'].forEach(id=>$(id).addEventListener('input',()=>{reviewState.settingsDirty=true;}));
$('capture-save-settings').addEventListener('click',()=>buttonTask('capture-save-settings',async()=>{await saveCaptureSettings();toast('检查已保存，建议已更新。');}));
$('capture-save-decision').addEventListener('click',()=>buttonTask('capture-save-decision',async()=>{
  if(reviewState.settingsDirty){toast('请先保存检查，再为当前结果填写复核结论。');return;}
  await changeCapture('decision',{status:$('capture-decision').value,reason:$('capture-reason').value});$('capture-reason').value='';toast('人工复核已保存。');
}));
$('capture-bookmark').addEventListener('click',()=>buttonTask('capture-bookmark',async()=>{
  await changeCapture('bookmark',{t:currentCaptureTime(),note:$('capture-bookmark-note').value});$('capture-bookmark-note').value='';toast('定点已保存。');
}));
$('capture-select').addEventListener('change',e=>loadCapture(e.target.value));
$('capture-seek').addEventListener('click',()=>seekCapture(Number($('capture-time').value)));
$('capture-time').addEventListener('keydown',e=>{if(e.key==='Enter')seekCapture(Number(e.target.value));});
$('capture-back').addEventListener('click',()=>seekCapture(Math.max(0,currentCaptureTime()-.1)));
$('capture-forward').addEventListener('click',()=>seekCapture(Math.min(reviewState.capture.media.duration,currentCaptureTime()+.1)));
$('capture-video').addEventListener('timeupdate',()=>{if(document.activeElement!==$('capture-time'))$('capture-time').value=fmt(currentCaptureTime(),3);});
for(const [id,event] of [['capture-video','loadeddata'],['capture-image','load']])$(id).addEventListener(event,()=>{reviewState.mediaReady=true;renderVisionConfig();});
for(const id of ['capture-video','capture-image'])$(id).addEventListener('error',()=>{if(!$(id).getAttribute('src'))return;reviewState.mediaReady=false;renderVisionConfig();captureNotice('当前浏览器无法解码这份素材，请转为 MP4/H.264 或 PNG/JPEG 后重新导入。',true);});

function readMediaMetadata(file) {
  return new Promise((resolve,reject)=>{
    const image=/image\//.test(file.type)||/\.(jpe?g|png)$/i.test(file.name);
    const el=document.createElement(image?'img':'video'),url=URL.createObjectURL(file);
    const finish=(error)=>{clearTimeout(timer);URL.revokeObjectURL(url);el.removeAttribute('src');if(error)reject(error);};
    const timer=setTimeout(()=>finish(new Error('读取素材超时，请先分段或转换格式。')),15000);
    el.onerror=()=>finish(new Error('浏览器无法解码该文件，请使用 MP4/H.264 或 PNG/JPEG。'));
    el[image?'onload':'onloadeddata']=()=>{
      const meta={width:image?el.naturalWidth:el.videoWidth,height:image?el.naturalHeight:el.videoHeight,duration:image?0:el.duration,decoded:true};
      if(!meta.width||!Number.isFinite(meta.duration)||meta.duration>7200){finish(new Error('素材尺寸或时长无效，视频最长 2 小时。'));return;}
      finish();resolve(meta);
    };
    if(!image){el.preload='auto';el.muted=true;}el.src=url;
  });
}
$('import-capture').addEventListener('click',()=>$('capture-file').click());
$('capture-file').addEventListener('change',async e=>{
  const file=e.target.files[0];e.target.value='';if(!file)return;
  await buttonTask('import-capture',async()=>{
    if(file.size>100*1024*1024)throw new Error('单个素材不能超过 100 MB，请先分段。');
    captureNotice('正在读取并保存素材到本机…');
    try {
      const meta=await readMediaMetadata(file);
      const response=await fetch(`/api/captures/import?${new URLSearchParams({name:file.name,meta:JSON.stringify(meta)})}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});
      const value=await response.json();if(!response.ok)throw new Error(value.error||'导入失败');
      reviewState.captures.unshift(value);renderCaptureSelector();await loadCapture(value.id);
      captureNotice('素材已保存在本机。先定位关键时刻，再确认用途与画面质量。');
    }catch(error){captureNotice(error.message,true);throw error;}
  });
});
$('import-telemetry').addEventListener('click',()=>$('telemetry-file').click());
$('telemetry-file').addEventListener('change',async e=>{
  const file=e.target.files[0];e.target.value='';if(!file)return;
  await buttonTask('import-telemetry',async()=>{
    if(file.size>16*1024*1024)throw new Error('动作 JSON 不能超过 16 MB。');
    const id=reviewState.capture?.id,payload=JSON.parse(await file.text());
    if(id!==reviewState.capture?.id)throw new Error('当前素材已切换，请重新选择动作记录。');
    await changeCapture('telemetry',payload);toast('动作记录已关联。请确认单位、关节顺序和对齐依据。');
  });
});
$('telemetry-example').addEventListener('click',()=>{
  const example={action_description:'填写真实动作含义、维度顺序和单位，如关节目标位置 / rad',state_description:'填写真实状态含义、维度顺序和单位，如实测关节位置 / rad',clock_alignment:'填写真实对齐方式；t 为相对视频起点的秒数',samples:[{t:0,action:[],state:[]},{t:.02,action:[],state:[]}]};
  downloadBlob(new Blob([JSON.stringify(example,null,2)],{type:'application/json'}),'动作记录格式-请填入真实数据.json');toast('格式文件已下载。空数组仅作占位，必须填入真实记录。');
});
$('export-capture').addEventListener('click',()=>buttonTask('export-capture',async()=>{
  if(reviewState.settingsDirty){toast('请先保存检查，再导出当前复核结果。');return;}
  await downloadPackage(`/api/captures/${reviewState.capture.id}/export`,`采集复核-${reviewState.capture.id}.zip`);
}));
function waitForSeek(video) {
  if(!video.seeking)return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const done=()=>{clearTimeout(timer);video.removeEventListener('seeked',done);resolve();};
    const timer=setTimeout(()=>{video.removeEventListener('seeked',done);reject(new Error('画面还在定位，请稍后重试。'));},5000);
    video.addEventListener('seeked',done,{once:true});
  });
}
$('analyze-frame').addEventListener('click',async()=>{
  if(reviewState.analyzing||!reviewState.mediaReady)return;
  if(reviewState.settingsDirty){toast('请先保存检查和目标提示，再分析当前画面。');return;}
  const record=reviewState.capture,id=record.id;
  reviewState.analyzing=true;renderVisionConfig();
  try {
    const source=record.kind==='video'?$('capture-video'):$('capture-image');
    if(record.kind==='video'){source.pause();await waitForSeek(source);}
    if(reviewState.capture?.id!==id)throw new Error('素材已切换，请在当前素材重新分析。');
    const t=currentCaptureTime(),w=record.kind==='video'?source.videoWidth:source.naturalWidth,h=record.kind==='video'?source.videoHeight:source.naturalHeight;
    if(!w||!h)throw new Error('画面尚未解码，请稍后重试。');
    const scale=Math.min(1,1280/Math.max(w,h)),canvas=document.createElement('canvas');canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
    canvas.getContext('2d').drawImage(source,0,0,canvas.width,canvas.height);
    const value=await api(`/api/captures/${id}/analyze`,{t,image:canvas.toDataURL('image/jpeg',.9)});
    updateCaptureRecord(value);toast('分析完成，发送画面与结果已一起保存。');
  }catch(e){toast(e.message);captureNotice(`分析未完成：${e.message}`,true);}
  finally{reviewState.analyzing=false;renderVisionConfig();}
});
