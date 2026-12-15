"""Self-contained report with synchronized RGB previews at the actual query ticks."""
import base64
import io
import json

from PIL import Image


def preview(frames):
    canvas = Image.new("RGB", (240 * len(frames), 180))
    for i, rgb in enumerate(frames):
        canvas.paste(Image.fromarray(rgb).resize((240, 180), Image.Resampling.BILINEAR), (240*i, 0))
    stream = io.BytesIO()
    canvas.save(stream, "JPEG", quality=74)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def write_report(out, summary, timing, protocol, episodes):
    data = dict(summary=summary, timing=timing, episodes=episodes, joints=protocol["joint_names"],
                cameras=protocol["cameras"], fps=protocol["fps"])
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (out / "report.html").write_text(HTML.replace("__DATA__", payload), encoding="utf8")


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>真机示范 · 离线对照</title>
<style>
body{margin:3em auto;max-width:960px;padding:0 5%;background:#f5f6f8;color:#14243a;font:16px/1.6 system-ui}
h1{line-height:1.2}small,footer{color:#49627e}section{background:white;border-radius:12px;padding:20px;margin:20px 0}
select,button{padding:6px 10px;font:inherit;border:1px solid #b7c2d1;border-radius:8px;background:white;margin:5px}
img{display:block;width:100%;margin:8px 0}canvas,input{width:100%}b,output{font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;text-align:right}td,th{padding:7px;border-bottom:1px solid #dde3ea}
td:first-child,th:first-child{text-align:left}input{accent-color:#056964}button{cursor:pointer}
</style>
<small>TRACK 1　/　30 Hz　/　留出示范</small><h1 id="title"></h1>
<p>每次查询都使用示范的当前图像和关节状态。曲线展示模型给出的前一段动作，未让模型控制画面中的机械臂。误差越小越好。</p>
<section><table><thead><tr><th>平均绝对误差</th><th>模型</th><th>保持当前位置</th></tr></thead><tbody id="scores"></tbody></table>
<p id="timing"></p><small id="detail"></small></section>
<section><label>示范 <select id="ep"></select></label> <label>关节 <select id="joint"></select></label>
<button id="play">播放</button> <output id="time"></output><img id="rgb" alt="同步相机画面">
<small id="cams"></small><input type="range" id="tick" min="0" value="0" aria-label="查询时刻">
<div id="legend"></div><canvas id="plot" width="1100" height="300"></canvas></section>
<footer>画面按查询步长取样。每个预测段的起点使用真实观测。延迟含缩放、推理和结果回传，不含视频解码、摄像头或控制台开销。详情见同目录 CSV 和 JSON。</footer>
<script>
const data=__DATA__, $=id=>document.getElementById(id), s=data.summary, m=s.metrics, h=s.execution_horizon;
const fmt=v=>v==null?'—':v.toFixed(2);
$('title').textContent=s.task.toUpperCase()+' · '+s.policy+' / 第 '+s.epoch+' 轮';
for (const [k,label] of [['first','第一步'],['executed','前 '+h+' 步'],['chunk','整段 '+s.chunk_size+' 步'],['moving','运动段'],['still','静止段']]) {
 const row=$('scores').insertRow();for (const val of [label,fmt(m[k+'_mae']),fmt(m[k+'_hold_mae'])]) row.insertCell().textContent=val;
}
$('timing').textContent='单次推理 P50 / P95　'+fmt(data.timing.p50_ms)+' / '+fmt(data.timing.p95_ms)+' ms　·　越界 '+m.out_of_range_steps+' 步　·　夹爪事件漏检 '+m.missed_events+' / '+m.events;
$('detail').textContent=s.held_out+' 条示范，汇总 '+s.seeds.length+' 组采样。下方展示种子 '+s.seeds[0]+'。关节为归一化值，夹爪为百分比。';
data.episodes.forEach((e,i)=>$('ep').add(new Option('#'+e.id,i)));
data.joints.forEach((name,i)=>$('joint').add(new Option(name,i)));
$('cams').textContent=data.cameras.join('　 /　 ');
let timer=null;
function draw(){
 const e=data.episodes[+$('ep').value], j=+$('joint').value, r=$('tick'), n=e.expert.length;
 r.max=e.pictures.length-1; const q=+r.value,t=q*h;
 $('time').textContent='第 '+(t+e.start)+' 帧　'+fmt((t+e.start)/data.fps)+' s';
 $('rgb').src='data:image/jpeg;base64,'+e.pictures[q];
 const c=$('plot').getContext('2d'),lines=[['state','实测','#65768e'],['expert','示范','#087e70'],['predicted','预测','#c04d24']];
 const a=lines.flatMap(([k])=>e[k].map(v=>v[j])),lo=Math.min(...a)-1,hi=Math.max(...a)+1;
 const x=i=>80+i*1000/Math.max(1,n-1),y=v=>270-245*(v-lo)/(hi-lo);
 c.clearRect(0,0,1100,300);c.font='17px system-ui';c.fillStyle='#65768e';
 for(const v of [hi,(hi+lo)/2,lo]){c.fillText(fmt(v),4,y(v)+5);c.fillRect(80,y(v),1000,0.6)}
 c.fillRect(x(t),12,2,270);$('legend').replaceChildren();
 for(const [k,label,color] of lines){
   const b=document.createElement('b');b.style.color=color;b.textContent=label+' '+fmt(e[k][t][j])+'　';$('legend').append(b);
   c.beginPath();c.lineWidth=2.5;c.strokeStyle=color;e[k].forEach((v,i)=>c.lineTo(x(i),y(v[j])));c.stroke();
 }
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='暂停';
 timer=setInterval(()=>{const r=$('tick');r.value=(+r.value+1)%(+r.max+1);draw()},1000*h/data.fps)};
$('ep').onchange=()=>{stop();$('tick').value=0;draw()};$('joint').onchange=draw;$('tick').oninput=draw;draw();
</script></html>"""
