"""Build a self-contained review page adjacent to the videos directory."""
import json
import sys
from pathlib import Path
from interactions import ROOT, load

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RetailAction · Paired review</title>
<style>
*{box-sizing:border-box}body{background:#101a21;color:#e8f1f5;font:16px system-ui;margin:0 auto;max-width:1080px;padding:22px}
header,nav,footer,.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,footer{justify-content:space-between}
h1{font-size:26px;letter-spacing:-.7px;margin:0}small,footer,p{color:#b2c5d0;font-size:14px}
button,select{font:inherit;color:inherit;background:#213541;border:1px solid #405768;border-radius:7px;padding:8px;cursor:pointer}
button:disabled{opacity:.4}button:hover{background:#324958}nav{margin:20px 0}
main{display:grid;grid-template-columns:1fr 1fr;gap:14px}.view{position:relative;background:#000;aspect-ratio:1;overflow:hidden;border-radius:10px}
video{width:100%;height:100%;display:block}.point{position:absolute;transform:translate(-50%,-50%);width:8%;aspect-ratio:1;border:3px solid #ffda55;border-radius:50%;box-shadow:0 0 0 1px #102030;pointer-events:none}
strong{color:#71e0c7}input{width:100%;accent-color:#71e0c7;margin:18px 0}
article>div:last-child{padding:6px 0;font-size:14px}.bar{margin:10px 0}footer{margin-top:18px;border-top:1px solid #344853;padding-top:14px}
a{color:#71e0c7}@media(max-width:680px){main{grid-template-columns:1fr}body{padding:14px}select{max-width:100%}}
</style>
<header><h1>RetailAction / Paired review</h1><strong id="total"></strong></header>
<nav><select id="split" aria-label="Partition"><option value="train">Training</option><option value="validation">Validation</option></select>
<select id="kind" aria-label="Filter by action"><option value="">All actions</option><option value="pickup">Pickup</option><option value="put_back">Put-back</option><option value="touch">Touch</option><option value="empty">No labelled action</option></select>
<button id="prev">Previous</button><select id="scene" aria-label="Scene"></select><button id="next">Next</button></nav>
<div id="actions" class="bar"></div><main id="panes"></main>
<input aria-label="Relative position in both clips" type="range" min="0" max="1000" id="scrub">
<div class="bar"><button id="play">Play</button><button id="back">−1 frame</button><button id="step">+1 frame</button>
<label><input id="marks" type="checkbox" checked style="width:auto;margin:0"> Show contact points</label></div>
<p>Yellow rings mark annotated contact locations during each action. Buttons jump to the midpoint in each view. The slider follows relative clip progress. Frames are sampled unevenly in real time.</p>
<footer><span>Standard Cognition · RetailAction via Voxel51</span><a href="STANDARD-LICENSE.txt">Standard.AI Dataset License</a><a href="Notice.txt">Notice</a></footer>
<script>
const data=__ROWS__, $=id=>document.getElementById(id), label=s=>s.replace('_',' ');
let list,row,views,timer;
const players=[0,1].map(i=>{
 const panel=document.createElement('article');
 panel.innerHTML='<div class="view"><video muted playsinline preload="auto"></video></div><div></div>';
 $('panes').append(panel);
 const v=panel.querySelector('video');
 v.onloadedmetadata=()=>draw(i);
 v.onerror=()=>panel.lastChild.textContent='Cannot open clip. Extract the entire ZIP and use an H.264 browser.';
 return v;
});
function draw(i){
 const v=players[i], view=views[i], f=view.position;
 if(v.readyState && Number.isFinite(v.duration)) v.currentTime=(f+.25)*v.duration/view.frames;
 v.parentElement.querySelectorAll('.point').forEach(e=>e.remove());
 const active=view.events.filter(e=>e.start<=f && f<e.stop);
 if($('marks').checked) for(const e of active){
 const el=document.createElement('span');el.className='point';el.style.left=e.x*100+'%';el.style.top=e.y*100+'%';v.parentElement.append(el)}
 v.parentElement.nextSibling.textContent='View '+(i+1)+' · Frame '+(f+1)+' / '+view.frames+' · '+(active.map(e=>label(e.label)).join(', ')||'No active label');
}
function setPos(fn){views.forEach((view,i)=>{view.position=Math.min(view.frames-1,Math.max(0,fn(view,i)));draw(i)});
 $('scrub').value=Math.round(1000*views[0].position/Math.max(1,views[0].frames-1))}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
function load(){
 stop();const idx=$('scene').selectedIndex;row=list[idx];views=Object.values(row.views);
 $('prev').disabled=idx<=0;$('next').disabled=idx>=list.length-1;
 $('total').textContent=(idx+1)+' of '+list.length+' scenes';
 players.forEach((v,i)=>{v.src='videos/'+views[i].file});
 $('actions').replaceChildren();
 row.labels.forEach((l,j)=>{const b=document.createElement('button');b.textContent=(j+1)+' · '+label(l);
 b.onclick=()=>{stop();setPos(v=>Math.floor((v.events[j].start+v.events[j].stop-1)/2))};$('actions').append(b)});
 if(!row.labels.length)$('actions').textContent='No annotated action';
 setPos(v=>0);
}
function filter(){
 const k=$('kind').value;
 list=data.filter(r=>r.split===$('split').value && (!k||r.labels.includes(k)||k==='empty'&&!r.labels.length));
 $('scene').replaceChildren(...list.map(r=>new Option(r.id+' · '+label(r.target),r.id)));load()
}
$('prev').onclick=()=>{$('scene').selectedIndex--;load()};$('next').onclick=()=>{$('scene').selectedIndex++;load()};
$('scene').onchange=load;$('kind').onchange=$('split').onchange=filter;
$('marks').onchange=()=>players.forEach((v,i)=>draw(i));
$('scrub').oninput=()=>{stop();setPos(v=>Math.round($('scrub').value*(v.frames-1)/1000))};
$('back').onclick=()=>{stop();setPos(v=>v.position-1)};$('step').onclick=()=>{stop();setPos(v=>v.position+1)};
$('play').onclick=()=>{if(timer)return stop();if(views.every(v=>v.position===v.frames-1))setPos(()=>0);
timer=setInterval(()=>{setPos(v=>v.position+1);if(views.every(v=>v.position===v.frames-1))stop()},200);$('play').textContent='Pause'};
filter()
</script></html>"""

if __name__ == '__main__':
    data = json.dumps(load(ROOT/'starter.jsonl')).replace('<', r'\u003c')
    (Path(sys.argv[1])/'Review.html').write_text(HTML.replace('__ROWS__',data),encoding='utf-8')
