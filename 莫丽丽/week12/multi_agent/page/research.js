'use strict';
const $=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const views=['决策总览','研究简报','方向与补研','证据核对','版本历史'];
const templates={
 '市场概览':{focus:'市场规模、需求变化、竞争格局',evidence:'优先官方统计和企业原始披露'},
 '新品立项':{focus:'用户痛点、细分市场、价格带、替代产品',evidence:'用户研究样本、同价位销量、产品规格'},
 '竞品分析':{focus:'品牌份额、价格策略、功能差异、目标客群',evidence:'注明份额口径，区分销量与销售额'},
 '渠道评估':{focus:'渠道销售、客户转化、竞品分布、获客成本',channels:'京东、天猫、抖音',evidence:'优先同周期、同价格带的零售监测'},
 '自定义':{}
};
const labels={template:'研究模板',decision:'需要支持的业务决策',product:'产品与价格带',region:'目标地区',period:'研究周期',channels:'候选渠道或品牌',focus:'重点维度',evidence:'证据要求'};
let snap=null, library=[],versions=[],view=0,latest=0,working=false,plan=null,draft=null,attach=false,rows=[],filter='全部',keyword='',selectedSection='全部',expanded=false;
const R=()=>snap?.report||{}, secs=()=>R().sections||[], current=()=>snap&&snap.version===latest;
const btn=(text,action,cls='',extra='')=>'<button class="'+cls+'" data-do="'+action+'" '+extra+'>'+esc(text)+'</button>';
const empty=text=>'<p class="empty">'+esc(text)+'</p>';
const badge=(v,w=false)=>'<span class="tag'+(w?' warn':'')+'">'+esc(v)+'</span>';
const card=(title,html)=>'<section class="panel"><h2>'+esc(title)+'</h2>'+html+'</section>';
const opts=(arr,sel)=>arr.map(x=>'<option '+(x===sel?'selected':'')+'>'+esc(x)+'</option>').join('');
function field(k,label,value='',choices=null,wide=false,long=false){
 const input=choices?'<select name="'+k+'">'+opts(choices,value)+'</select>':long?'<textarea name="'+k+'" rows="3">'+esc(value)+'</textarea>':'<input name="'+k+'" value="'+esc(value)+'">';
 return '<label class="field '+(wide?'wide':'')+'">'+esc(label)+input+'</label>';
}
const formVals=id=>Object.fromEntries(new FormData($(id)));
function msg(text=''){ $('status').hidden=!text;$('status').textContent=text; }
function modal(html){$('dialogBody').innerHTML=html;if(!$('dialog').open)$('dialog').showModal();}
function close(){if($('dialog').open)$('dialog').close();}
async function api(path,data){const res=await fetch('/api/'+path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{});const obj=await res.json();if(!res.ok)throw Error(obj.error||'请求失败');return obj;}
const qs=(project,version)=>new URLSearchParams({project,version:version||0}).toString();
async function refresh(s){
 snap=s;
 [library,versions]=await Promise.all([api('projects'),api('history?project='+encodeURIComponent(s.project))]);
 latest=versions[0].version;
 $('project').innerHTML=library.map(p=>'<option value="'+esc(p.project)+'">'+esc(p.title)+'</option>').join('');$('project').value=s.project;
 rows=[];selectedSection='全部';expanded=false;render();
}
async function openProject(id,version){await refresh(await api('version?'+qs(id,version)));}
function nav(){ $('nav').innerHTML=views.map((v,i)=>btn(v,'view',view===i?'active':'','data-i="'+i+'"')).join('');$('crumb').textContent=views[view];}
function refs(ids){return '<div class="chips">'+ids.map(id=>btn(id,'source','tiny ref','data-id="'+esc(id)+'"')).join('')+'</div>';}
function finding(f){return '<div class="line"><p>'+esc(f.text)+'</p>'+refs(f.source_ids)+'</div>';}
function source(id){for(const s of secs())if(s.sources[id])return s.sources[id];return null;}
function url(src){try{const u=new URL(src.url);if(['http:','https:'].includes(u.protocol))return '<a target="_blank" rel="noopener noreferrer" href="'+esc(u.href)+'">'+esc(src.title)+' ↗</a>';}catch{}return esc(src.title);}
function sourceDetails(id){const s=source(id);return s?'<h3>'+esc(id)+' · '+url(s)+'</h3><p class="meta">网页发布日期 · '+esc(s.published_date||'来源未披露')+'</p><p class="quote">'+esc(s.excerpt)+'</p>':empty('来源不存在');}
function heading(t,side=''){return '<div class="row heading"><h1>'+esc(t)+'</h1>'+side+'</div>';}
function render(){
 nav();if(!snap){$('body').innerHTML=heading('研究项目')+empty('从左侧新建研究开始。');return;}
 const old=current()?'':'<p class="notice">正在查看历史版本 V'+snap.version+'。 '+btn('返回最新版本','latest','tiny')+'</p>';
 $('body').innerHTML=old+[overview,briefPage,directions,evidencePage,historyPage][view]();
}
function overview(){
 const r=R(),summary=r.summary||[],g=r.gaps||[],dv=r.decision_view||{};
 const title=library.find(p=>p.project===snap.project)?.title||r.question;
 const hero='<section class="hero">'+badge('V'+snap.version)+' '+badge(r.brief?.template||'研究项目')+'<h1>'+esc(title)+'</h1><small>'+esc(r.brief?.decision||r.question)+'</small></section>';
 if(r.mode==='direct')return hero+card('直接回答','<p>'+esc(r.answer)+'</p><small>'+esc(r.reason)+'</small>');
 const kpis=[[secs().length,'研究方向'],[secs().reduce((n,s)=>n+Object.keys(s.sources).length,0),'来源条目'],[summary.length,'综合结论'],[g.length,'资料缺口']];
 const stats='<div class="kpis">'+kpis.map(([n,t])=>'<div class="kpi"><strong>'+n+'</strong><span>'+t+'</span></div>').join('')+'</div>';
 const highlights=card('关键发现',summary.length?(expanded?summary:summary.slice(0,3)).map(finding).join('')+(summary.length>3?btn(expanded?'收起':'展开全部 '+summary.length+' 条','expand','tiny'):''):empty('暂无带引用的综合结论。'));
 const hints=secs().map((s,i)=>'<div class="line"><div class="row"><b>'+esc(s.angle.split(/[：:]/)[0])+'</b>'+badge(s.findings.length+' 条发现',!s.findings.length)+'</div><div class="bar"><i style="width:'+Math.min(100,s.findings.length*14)+'%"></i></div>'+btn(s.gap?'查看缺口与补研':'查看研究方向','direction','tiny','data-i="'+i+'"')+'</div>').join('');
 const acc=(dv.assumptions||[]).map(x=>'<li>'+esc(x)+'</li>').join('');
 const refreshButton=current()?btn('生成 / 更新决策摘要','summarize','primary'):'';
 return hero+stats+(r.summary_pending?'<div class="notice">证据或研究方向已更新，当前仍展示上次摘要。</div>':'')+
 '<div class="grid"><div class="stack">'+highlights+card('业务含义和行动条件',(dv.implications||[]).map(finding).join('')+(dv.actions||[]).map(f=>'<h4>建议行动</h4>'+finding(f)).join('')+(!dv.actions?.length?empty('更新决策摘要可生成有证据支持的业务含义与条件性建议。'):'')+refreshButton)+'</div><div class="stack">'+card('研究覆盖',hints)+card('待确认事项',(acc?'<ul>'+acc+'</ul>':'')+g.map(x=>'<details class="detail"><summary>'+esc(x.split('：')[0])+'</summary><p>'+esc(x)+'</p></details>').join('')+(!g.length&&!acc?empty('当前没有记录待确认事项。'):''))+'</div></div>';
}
function briefPage(){
 const r=R(),b=r.brief||{};
 return heading('研究简报',btn('基于简报启动新一轮','round','primary'))+
 '<div class="grid"><div>'+card('业务范围',Object.entries(labels).map(([k,l])=>'<div class="line"><small>'+l+'</small><p>'+esc(b[k]||'未填写')+'</p></div>').join(''))+'</div><div>'+card('派发计划','<p>'+esc(r.reason)+'</p>'+(r.tasks||[]).map(t=>'<div class="line"><h3>'+esc(t.angle)+'</h3><small>'+esc(t.query)+'</small></div>').join(''))+'</div></div>';
}
function briefDialog(reuse=false,keepDraft=false){
 attach=reuse&&!!snap;plan=null;
 if(!keepDraft)draft=attach?{...R().brief}:{template:'市场概览',region:'中国大陆',...templates['市场概览']};
 modal('<h2>'+ (attach?'同项目新一轮研究':'新建研究')+'</h2><form id="briefForm" class="fields">'+Object.entries(labels).map(([k,v])=>field(k,v,draft[k],k==='template'?Object.keys(templates):null,['decision','focus','evidence'].includes(k),k==='decision')).join('')+'</form><div class="actions">'+btn('预览 Agent 派发计划','plan','primary')+'</div>');
 $('briefForm').elements.template.onchange=e=>{const next=templates[e.target.value];for(const key of ['focus','evidence','channels'])$('briefForm').elements[key].value=next[key]||'';};
}
function planDialog(){
 modal('<h2>确认派发计划</h2><p>'+esc(plan.reason)+'</p><form id="planForm">'+(plan.tasks.length?plan.tasks.map((t,i)=>'<div class="card item">'+field('a'+i,'研究方向',t.angle)+field('q'+i,'联网搜索词',t.query)+btn('移除此方向','remove','tiny','data-i="'+i+'"')+'</div>').join(''):field('answer','直接回答',plan.answer||'',null,true,true))+'</form><div class="actions">'+btn('返回简报','editBrief')+(plan.tasks.length<4?btn('＋ 添加方向','add'):'')+btn(plan.tasks.length?'并行运行 '+plan.tasks.length+' 个方向':'保存直接回答','run','primary')+'</div>');
}
function readPlan(){const values=formVals('planForm');plan.tasks=plan.tasks.map((_,i)=>({angle:values['a'+i].trim(),query:values['q'+i].trim()}));if(!plan.tasks.length)plan.answer=values.answer;}
function directions(){
 return heading('方向与补研')+secs().map((s,i)=>'<section class="panel item" id="sec'+i+'"><div class="row">'+badge('方向 '+(i+1))+'<small>'+Object.keys(s.sources).length+' 条来源 · '+s.findings.length+' 条发现</small></div><h2>'+esc(s.angle)+'</h2><p class="meta">搜索词 · '+esc(s.query)+'</p>'+(s.gap?'<p class="notice">'+esc(s.gap)+'</p>':'')+'<details><summary>发现、来源与补研记录</summary>'+s.findings.map(finding).join('')+refs(Object.keys(s.sources))+(s.research_log||[]).map(x=>'<p class="meta">'+esc(x.at+' · '+x.instruction)+'</p>').join('')+'</details><div class="actions">'+(current()?['reanalyze','search','follow'].map((m,j)=>btn(['重新分析已有来源','补充搜索','追问此方向'][j],'refine','', 'data-i="'+i+'" data-mode="'+m+'"')).join(''):'')+'</div></section>').join('')+(!secs().length?empty('直接回答未派发研究员。'):'');
}
function evidenceRows(){
 const unique=new Map();
 for(const f of [...(R().summary||[]),...secs().flatMap(s=>s.findings)]){
  for(const id of f.source_ids){
   const key=JSON.stringify([f.text,id]);if(!unique.has(key))unique.set(key,{claim:f.text,id,src:source(id),review:R().reviews?.[f.text]?.[id]||{}});
  }
 }return Array.from(unique.values());
}
function evidencePage(){
 rows=evidenceRows();
 const matches=rows.map((r,i)=>({r,i})).filter(({r})=>(filter==='全部'||filter===(r.review.status||'待核实'))&&(selectedSection==='全部'||r.id.split('.')[0]===selectedSection)&&(!keyword||[r.claim,r.src?.title,r.id,r.review.note].join(' ').toLowerCase().includes(keyword.toLowerCase())));
 return heading('证据核对')+'<form id="filters" class="tools"><label>核验状态 <select name="state">'+opts(['全部','待核实','已核对','有争议'],filter)+'</select></label><label>研究方向 <select name="section">'+opts(['全部',...secs().map((_,i)=>'S'+(i+1))],selectedSection)+'</select></label><input aria-label="关键词" name="kw" value="'+esc(keyword)+'" placeholder="结论、来源或批注"><button>筛选</button><small>'+matches.length+' 组结论与来源</small></form>'+matches.map(({r,i})=>'<div class="card item"><div class="row">'+badge(r.review.status||'待核实',r.review.status!=='已核对')+btn(current()?'核对与批注':'查看核验','review','tiny','data-i="'+i+'"')+'</div><p>'+esc(r.claim)+'</p><small>'+esc(r.id)+' · '+url(r.src)+'</small>'+(r.review.note?'<p class="review-note">'+esc(r.review.note)+'</p>':'')+'</div>').join('')+(!matches.length?empty('没有符合条件的证据。'):'');
}
function reviewDialog(i){
 const r=rows[i],v=r.review;
 modal('<h2>核对结论与证据</h2><p>'+esc(r.claim)+'</p>'+sourceDetails(r.id)+'<form class="fields" id="reviewForm">'+field('status','核验状态',v.status||'待核实',['待核实','已核对','有争议'])+field('kind','来源类别',v.kind||'未披露',['未披露','原始统计','企业公告','行业报告','媒体转引','其他'])+field('date','网页发布日期',v.date??r.src.published_date)+field('period','数据所属期',v.period)+field('scope','统计对象 / 市场范围',v.scope)+field('metric','指标口径 / 单位',v.metric)+field('quote','支持原文（人工摘录）',v.quote,null,true,true)+field('note','核验备注',v.note,null,true,true)+'</form><small>空白字段表示尚未披露或尚待核对。</small><div class="actions">'+(current()?btn('保存核验并创建版本','saveReview','primary','data-i="'+i+'"'):'')+'</div>');
}
function historyPage(){
 return heading('版本历史')+card('对比两次研究','<div class="tools"><label>基准版本 <select id="before">'+versions.map((v,i)=>'<option value="'+v.version+'" '+(i===1?'selected':'')+'>V'+v.version+'</option>').join('')+'</select></label><label>目标版本 <select id="after">'+versions.map(v=>'<option value="'+v.version+'">V'+v.version+'</option>').join('')+'</select></label>'+btn('比较差异','compare')+'</div><div id="diff"></div>')+card('保存记录',versions.map(v=>'<div class="row line"><div><b>V'+v.version+' · '+esc(v.label)+'</b><div class="history-date">'+esc(new Date(v.created).toLocaleString())+'</div></div>'+btn('查看版本','version','tiny','data-i="'+v.version+'"')+'</div>').join(''));
}
function compare(a,b){
 const metrics={'来源链接':r=>secsOf(r).flatMap(s=>Object.values(s.sources).map(x=>x.url)),'分方向发现':r=>secsOf(r).flatMap(s=>s.findings.map(f=>s.angle+' · '+f.text)),'综合结论':r=>(r.summary||[]).map(x=>x.text),'待解决缺口':r=>r.gaps||[],'建议行动':r=>(r.decision_view?.actions||[]).map(x=>x.text),'人工核验':r=>Object.entries(r.reviews||{}).flatMap(([c,v])=>Object.entries(v).map(([id,y])=>c+' ['+id+'] '+Object.values(y).filter(Boolean).join(' / ')))};
 function secsOf(r){return r.sections||[];}
 return Object.entries(metrics).map(([name,fn])=>{const old=new Set(fn(a)),next=new Set(fn(b)),adds=[...next].filter(x=>!old.has(x)),drops=[...old].filter(x=>!next.has(x));return '<details class="detail"><summary>'+name+' · 新增 '+adds.length+' / 移除 '+drops.length+'</summary>'+[...adds.map(x=>'＋ '+x),...drops.map(x=>'− '+x)].map(x=>'<p>'+esc(x)+'</p>').join('')+'</details>';}).join('');
}
async function wrap(fn){if(working)return;working=true;try{await fn();}catch(e){msg(e.message);if($('dialog').open){let p=$('modalError');if(!p){p=document.createElement('p');p.id='modalError';p.className='notice';$('dialogBody').prepend(p);}p.textContent=e.message;}}finally{working=false;document.querySelectorAll('button[data-wait]').forEach(b=>{b.disabled=false;delete b.dataset.wait;});}}
async function mutate(action,payload,label){msg(label);const s=await api(action,{...payload,project:snap?.project,base:snap?.version});close();await refresh(s);msg('已保存 V'+s.version+' · '+versions[0].label);if(action==='refine'){const jump=document.createElement('button');jump.className='tiny';jump.textContent='查看本次变更';jump.dataset.do='recentDiff';$('status').append(' ',jump);}}
async function click(b){
 const act=b.dataset.do,i=Number(b.dataset.i);
 if(act==='view'){view=i;msg();render();return;}
 if(act==='latest'||act==='version'){await openProject(snap.project,act==='latest'?0:i);msg();return;}
 if(act==='editBrief'){briefDialog(attach,true);return;}
 if(act==='round'){briefDialog(true);return;}
 if(act==='expand'){expanded=!expanded;render();return;}
 if(act==='direction'){view=2;render();$('sec'+i).scrollIntoView();return;}
 if(act==='source'){modal(sourceDetails(b.dataset.id));return;}
 if(act==='review'){reviewDialog(i);return;}
 if(act==='saveReview'){await mutate('review',{...formVals('reviewForm'),claim:rows[i].claim,source:rows[i].id},'正在保存核验…');return;}
 if(act==='plan'){draft=formVals('briefForm');if(!draft.decision.trim())throw Error('请先填写业务决策');b.disabled=true;b.dataset.wait='1';b.textContent='规划中…';try{plan=await api('plan',{brief:draft});planDialog();}finally{b.textContent='预览 Agent 派发计划';}return;}
 if(act==='add'||act==='remove'){readPlan();if(act==='add')plan.tasks.push({angle:'',query:''});else plan.tasks.splice(i,1);planDialog();return;}
 if(act==='run'){readPlan();if(plan.tasks.some(t=>!t.angle||!t.query)||(!plan.tasks.length&&!plan.answer?.trim()))throw Error('请填全研究方向、搜索词，或直接回答内容');b.disabled=true;b.dataset.wait='1';b.textContent='运行中…';try{const s=await api('run',{brief:draft,plan,project:attach?snap.project:null,base:attach?snap.version:0});view=0;close();await refresh(s);msg('调研完成，已保存版本。');}finally{b.textContent='运行计划';}return;}
 if(act==='refine'){const mode=b.dataset.mode;modal('<h2>'+esc(b.textContent)+'</h2><p>'+esc(secs()[i].angle)+'</p><form id="refineForm">'+field('note',mode==='search'?'补充搜索词（含研究对象和范围）':mode==='follow'?'追问内容':'分析重点（可选）',mode==='search'?secs()[i].query:'',null,true,true)+'</form><p class="meta">'+(mode==='search'?'检索新材料后与已有来源合并。':'使用该方向已保存的来源进行分析。')+'</p>'+btn('执行补研','sendRefine','primary','data-i="'+i+'" data-mode="'+mode+'"'));return;}
 if(act==='sendRefine'){b.disabled=true;b.dataset.wait='1';b.textContent='补研中…';try{await mutate('refine',{index:i,operation:b.dataset.mode,note:formVals('refineForm').note},'正在补研，旧版本仍可查阅…');}finally{b.textContent='执行补研';}return;}
 if(act==='summarize'){await mutate('summary',{},'正在根据当前发现和核验重新撰写摘要…');return;}
 if(act==='recentDiff'){view=4;render();b=document.querySelector('[data-do=compare]');return click(b);}
 if(act==='compare'){const a=$('before').value,c=$('after').value;if(a===c){$('diff').textContent='请选择两个不同的版本。';return;}const [x,y]=await Promise.all([api('version?'+qs(snap.project,a)),api('version?'+qs(snap.project,c))]);$('diff').innerHTML=compare(x.report,y.report);}
}
document.addEventListener('click',e=>{const b=e.target.closest('[data-do]');if(b){e.preventDefault();wrap(()=>click(b));}});
document.addEventListener('submit',e=>{if(e.target.id==='filters'){e.preventDefault();const v=formVals('filters');filter=v.state;selectedSection=v.section;keyword=v.kw;render();}else if(e.target.id?.endsWith('Form')){e.preventDefault();}});
$('new').onclick=()=>{if(!working)briefDialog();};
$('project').onchange=()=>wrap(async()=>{view=0;filter='全部';keyword='';await openProject($('project').value);msg();});
$('export').onclick=()=>{if(!snap)return;modal('<h2>导出当前报告 · V'+snap.version+'</h2><div class="actions">'+[['docx','Word 汇报文档'],['md','Markdown 文档'],['json','完整 JSON 数据']].map(([fmt,label])=>'<a class="button" href="/api/export?'+qs(snap.project,snap.version)+'&format='+fmt+'">'+label+'</a>').join('')+'</div>');};
wrap(async()=>{library=await api('projects');if(library.length)await openProject(library[0].project);else render();});
