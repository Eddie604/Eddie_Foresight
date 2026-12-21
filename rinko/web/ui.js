const $=id=>document.getElementById(id);
let runs=[],current=null,session=null,view='orbit',tab='obs',busy=false;
const models={tri:'Triad',probe:'Probe',court:'Court',kernel:'Kernel',rules:'Rules',transplant:'Transplant'};
const tasks={boundary:'边界判断',switch:'条件切换',pair:'三值组合'};
function plot(){
 if(!current)return;
 const r=current,correct=96-r.errors;
 $('meta').textContent=models[r.model]+'   ·   '+tasks[r.task]+'   ·   第 '+r.round+' 轮   ·   种子 '+r.seed;
 $('good').textContent=correct;$('bad').textContent=r.errors;
 $('point').textContent='选择样本查看详情';
 const svg=$('plot'),points=[];
 let html='<defs><filter id="glow" x="-150%" y="-150%" width="400%" height="400%"><feGaussianBlur stdDeviation="5"/></filter><radialGradient id="core" cx="34%" cy="30%"><stop stop-color="#f1eaff"/><stop offset=".55" stop-color="#ab94ff"/><stop offset="1" stop-color="#6740df"/></radialGradient></defs>';
 if(view==='orbit'){
   for(let i=0;i<80;i++)html+='<circle cx="'+(i*353%740)+'" cy="'+(i*i*23%295)+'" r="'+(i%3*.36+.45)+'" fill="#d0d6ff" opacity=".32"/>';
   [0,1,2].forEach(g=>{
     const a=[-19,19,-3][g],rx=[238,238,288][g],ry=[89,89,110][g];
     html+='<g transform="rotate('+a+' 370 149)"><ellipse cx="370" cy="149" rx="'+rx+'" ry="'+ry+'" stroke="#b9abff" stroke-opacity=".45" stroke-width="1.25" fill="none"/><ellipse cx="370" cy="149" rx="'+(rx-17)+'" ry="'+(ry-14)+'" stroke="#aca0fd" stroke-opacity=".33" stroke-dasharray="3 6" fill="none"/></g>';
     const ids=r.inputs.map((x,i)=>i).filter(i=>r.inputs[i][1]===g).sort((i,j)=>r.inputs[i].join('').localeCompare(r.inputs[j].join('')));
     ids.forEach((idx,k)=>{
       const t=2*Math.PI*(k+g*.31)/ids.length,c=Math.cos(a*Math.PI/180),s=Math.sin(a*Math.PI/180);
       points.push([idx,370+c*rx*Math.cos(t)-s*ry*Math.sin(t),149+s*rx*Math.cos(t)+c*ry*Math.sin(t),4.6+1.2*Math.sin(t)]);
     });
   });
   html+='<circle cx="370" cy="149" r="32" fill="#a988ff" opacity=".23" filter="url(#glow)"/><circle cx="370" cy="149" r="28" fill="none" stroke="#c5bbff" opacity=".4"/><circle cx="370" cy="149" r="17" fill="url(#core)"/>';
 }else for(let i=0;i<96;i++)points.push([i,62+(i%16)*41,33+Math.floor(i/16)*46,10]);
 points.forEach(([i,x,y,z])=>{
   const ok=r.predictions[i]===r.labels[i],color=ok?'#67e9dc':'#ff8976';
   html+='<circle cx="'+x+'" cy="'+y+'" r="'+(z+2)+'" fill="'+color+'" opacity=".48" filter="url(#glow)" pointer-events="none"/><circle class="sample" data-i="'+i+'" cx="'+x+'" cy="'+y+'" r="'+(z+(ok?0:1.4))+'" fill="'+color+'"/>';
 });
 svg.innerHTML=html;
 for(const n of svg.querySelectorAll('.sample')){
  const show=()=>{let i=+n.dataset.i;svg.querySelector('.picked')?.classList.remove('picked');n.classList.add('picked');$('point').textContent='#'+(i+1)+' · '+r.inputs[i].join(' ')+'　预测 '+r.predictions[i]+' / 实际 '+r.labels[i]};
  n.onclick=show;n.onmouseenter=show;
 }
}
const table=(h,rows)=>'<table><thead><tr>'+h.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function trace(){
 const r=current;if(!r)return;
 if(tab==='obs')$('body').innerHTML=r.observations.length?table(['次序','八维输入','标签','观测费用','剩余预算'],r.observations.map((x,i)=>[String(i+1).padStart(2,'0'),'<code>'+x.input.join(' ')+'</code>',x.label,x.price,x.left])):'<pre>本轮没有额外观测。</pre>';
 else if(tab==='memory'&&r.terms.length)$('body').innerHTML=table(['评分项','输入项 A','输入项 B','权重'],r.terms.map(([a,b,w],i)=>[i+7,a,b,w.toFixed(6)]));
 else{const pre=document.createElement('pre');pre.textContent=JSON.stringify(tab==='memory'?{引擎:models[r.model],证据数:r.evidence,评分项:r.terms,本轮记录:r.trace}:r,null,2);$('body').replaceChildren(pre)}
}
function render(r){
 current=r;plot();trace();
 const stats=[['预测准确率',((96-r.errors)/.96).toFixed(1)+'%', 'M22 12a10 10 0 1 1-10-10 10 10 0 0 1 10 10M8 12l3 3 5-6'],['主动观测',r.observations.length+' <em>次</em>','M2 12h5l3-8 4 16 3-8h5'],['预算消耗',r.credits+' <em>/ 18</em>','M13 2 4 14h7l-1 8 10-13h-8z'],['预测样本','96 <em>行</em>','M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z']];
 $('metrics').innerHTML=stats.map(([k,v,d])=>'<div class="metric"><svg viewBox="0 0 24 24"><path d="'+d+'"/></svg><div><small>'+k+'</small><strong>'+v+'</strong></div></div>').join('');
}
function update(){
 const last=runs.at(-1);
 const same=last&&last.model===$('model').value&&last.task===$('task').value;
 $('run').textContent=busy?'正在推理…':same?'▷　运行下一轮':'▷　开始新实验';
 $('notice').textContent=busy?'正在获取观测与预测结果':same?'沿用当前会话 · 下一轮 '+(last.round+1):'使用新会话，从第 1 轮开始';
 return same
}
async function go(){
 if(busy||!$('seed').reportValidity()||!$('seed').value)return;
 const same=update(),seed=+$('seed').value;
 const data={model:$('model').value,task:$('task').value,seed,session:same?session:null,round:runs.at(-1)?.round};
 busy=true;let fail='';
 const lock=()=>{for(const id of ['model','task','seed','dice','run','reset','history'])$(id).disabled=busy;update()};
 lock();
 try{
   const resp=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
   const v=await resp.json();if(!resp.ok)throw Error(v.error);
   session=v.session;runs.push(v.result);render(v.result);$('seed').value=(seed+1)%2147483648;$('export').disabled=false;
 }catch(e){fail='运行失败 · '+e.message}
 finally{busy=false;lock();if(fail)$('notice').textContent=fail}
}
function page(history){
 $('home').hidden=history;$('log').hidden=!history;$('lab').classList.toggle('active',!history);$('history').classList.toggle('active',history);$('heading').textContent=history?'运行记录':'实验工作台';
 if(history){
  $('log').innerHTML=table(['轮次','引擎','任务','种子','正确','预算',''],runs.map((r,i)=>[r.round,models[r.model],tasks[r.task],r.seed,(96-r.errors)+' / 96',r.credits,'<button data-id="'+i+'">查看</button>']).reverse());
  for(const b of $('log').querySelectorAll('button'))b.onclick=()=>{page(false);render(runs[+b.dataset.id]);$('notice').textContent='正在回看记录 · 运行将继续最新会话'};
 }else if(runs.length){render(runs.at(-1));update()}
}
$('history').onclick=()=>page(true);$('lab').onclick=()=>page(false);
$('run').onclick=go;$('seed').required=true;$('model').onchange=$('task').onchange=update;
$('dice').onclick=()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]%2147483648};
$('reset').onclick=()=>{if(confirm('清空本页记录和会话，重新运行默认示例？')){runs=[];session=null;$('seed').value=727;$('model').value='tri';$('task').value='boundary';go()}};
$('guide').onclick=()=>document.querySelector('dialog').showModal();$('close').onclick=()=>document.querySelector('dialog').close();
for(const id of ['orbit','matrix'])$(id).onclick=()=>{$(view).classList.remove('on');view=id;$(id).classList.add('on');plot()};
for(const id of ['obs','memory','detail'])$(id).onclick=()=>{$(tab).classList.remove('sel');tab=id;$(id).classList.add('sel');trace()};
$('export').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(runs,null,2)],{type:'application/json'}));a.download='rinko-runs.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500)};
fetch('/identity').then(r=>r.json()).then(a=>{$('name').textContent=a.romanized;$('cn').textContent=a.name;document.title=a.name+' '+a.romanized+' · Foresight'});
go();
