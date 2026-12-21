from pathlib import Path
import csv,json
db={s:list(csv.DictReader(open('out/'+s+'domains.csv'))) for s in ['main','reserve','closure']}
Path('实验复核.html').write_text("""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Foresight · 费用复核</title><style>
body{max-width:1050px;margin:4% auto;padding:1em;font:16px/1.7 system-ui;color:#132f40}h1{font-weight:650}h3{color:#086464}select,input{font:inherit;border:1px solid #b8cfd2;background:white;color:#143c40;padding:5px;border-radius:4px}input{width:80px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #dae4e8;padding:.3em}td:first-child,th:first-child{text-align:left}span{display:inline-block;height:9px}p{color:#40586a}header{padding:1em;background:#e2f1ed;border-radius:8px}small{display:block;color:#486071}label{display:inline-block;margin:.35em}</style>
<h1>Foresight · 跨任务费用复核</h1>
<p>切换试卷，比较相同题目上两种方法的每题平均损失。节省为对照减候选，正值有利于候选。按任务族等权。仅包含部署，不含训练和静态表的费用。</p>
<header><label>试卷 <select id="stage"><option value="main">主卷</option><option value="reserve">确认卷</option><option value="closure">八维挑战卷</option></select></label>
<label>对照 <select id="one"></select></label><label>候选 <select id="two"></select></label><br>
<label>每点信息费 <input id="q" min="0" type="number" value="0.25" step=".05"></label>
<label>每毫秒 CPU <input id="cpu" type="number" min="0" value=".02" step=".01"></label>
<label>每 KiB 状态费 <input id="kb" type="number" min="0" value=".01" step=".01"></label></header>
<h3 id="headline"></h3><div style="overflow:auto"><table><thead><tr><th>任务族</th><th>对照费用</th><th>候选费用</th><th>少错</th><th>节省</th><th>效果方向</th></tr></thead><tbody id="board"></tbody></table></div>
<p>PA / PC 为空工具先验，PB / PD 共享先验。T 后三位代表主动测量、表示扩展、学习评分程序。rules 为规则库，kernel 为投影与核方法，court 为延期审核，probe 为只在分歧处验证。详细定义见研究报告。</p>
<script>const db=DATA;
const el=x=>document.getElementById(x), n=x=>Math.max(0,+el(x).value), cost=r=>+r.err+(16+ +r.credits)*n('q')+r.cpu*n('cpu')+r.kb*n('kb');
function start(){let s=el('stage').value;for(let i of ['one','two']){el(i).innerHTML=[...new Set(db[s].map(x=>x.m))].map(x=>'<option>'+x+'</option>').join('');el(i).value=s=='closure'?'probe.'+(i=='one'?'fixed':'live'):i=='one'?'PA':'PC'}update()}
function update(){let z=db[el('stage').value],sub=id=>z.filter(x=>x.m==el(id).value),a=sub('one'),b=sub('two'),d=a.map((v,i)=>cost(v)-cost(b[i])),m=Math.max(.001,...d.map(Math.abs)),count=0;
el('board').innerHTML=a.map((v,i)=>{let e=v.err-b[i].err,t=d[i];if(t>0&&e>0)count++;return '<tr><td>'+v.tag+'</td><td>'+cost(v).toFixed(2)+'</td><td>'+cost(b[i]).toFixed(2)+'</td><td>'+e.toFixed(2)+'</td><td>'+t.toFixed(2)+'</td><td><span style="width:'+Math.abs(t)*90/m+'px;background:'+(t>0?'#138272':'#bf5030')+'"></span></td></tr>'}).join('');
el('headline').textContent='平均每题节省 '+(d.reduce((x,y)=>x+y)/d.length).toFixed(3)+'　同时少错且省费 '+count+' / '+d.length+' 族'}
document.querySelectorAll('input,select').forEach(e=>e.oninput=e.id=='stage'?start:update);start()</script></html>""".replace('DATA',json.dumps(db,ensure_ascii=False)))
