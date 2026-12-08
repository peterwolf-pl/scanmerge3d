/* Local-only canvas and WebGL preview. No CDN dependencies. */
(()=>{
"use strict";
const $=id=>document.getElementById(id);
const pc=$("planCanvas"),ctx=pc.getContext("2d");
let plan=null, markers=[], layers=new Set(), comparison=null, cmpVisible=new Set(["cad_original","lidar_derived","roomplan","registered_reconstruction"]), scale=1, center=[0,0], drag=null;
const cmpColors={cad_original:"#56b6c2",lidar_derived:"#46d8ad",roomplan:"#e5c07b",registered_reconstruction:"#c678dd"};
function size(c){const d=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(c.clientWidth*d)),h=Math.max(1,Math.round(c.clientHeight*d));if(c.width!==w||c.height!==h){c.width=w;c.height=h}return [w,h]}
function screen(x,y){return [(x-center[0])*scale+pc.width/2,(center[1]-y)*scale+pc.height/2]}
function world(x,y){return [(x-pc.width/2)/scale+center[0],center[1]-(y-pc.height/2)/scale]}
function pointer(c,e){const r=c.getBoundingClientRect();return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]}
function comparisonBounds(){
 if(!comparison||!comparison.layers)return null;
 let loX=Infinity,loY=Infinity,hiX=-Infinity,hiY=-Infinity;
 for(const [key,layer] of Object.entries(comparison.layers)){
  if(!cmpVisible.has(key)||!layer)continue;
  for(const poly of layer.polylines||[]){
   for(const [x,y] of (poly.points_xz||poly)){loX=Math.min(loX,x);loY=Math.min(loY,y);hiX=Math.max(hiX,x);hiY=Math.max(hiY,y)}
  }
  for(const pt of layer.points||[]){loX=Math.min(loX,pt[0]);loY=Math.min(loY,pt[1]);hiX=Math.max(hiX,pt[0]);hiY=Math.max(hiY,pt[1])}
 }
 return Number.isFinite(loX)?[loX,loY,hiX,hiY]:null;
}
function drawPlan(){size(pc);ctx.clearRect(0,0,pc.width,pc.height);if(!plan&&!comparison){ctx.fillStyle="#6e7681";ctx.font="14px system-ui";ctx.textAlign="center";ctx.fillText("No DXF floor plan loaded",pc.width/2,pc.height/2);ctx.textAlign="left";return}
if(plan){
 ctx.strokeStyle="#a5a9ae";ctx.lineWidth=1.2;
 for(const p of plan.polylines){if(!layers.has(p.layer))continue;ctx.beginPath();p.points.forEach(([x,y],i)=>{const s=screen(x,y);if(i===0)ctx.moveTo(...s);else ctx.lineTo(...s)});ctx.stroke()}
}
if(comparison&&comparison.layers){
 for(const [key,layer] of Object.entries(comparison.layers)){
  if(!cmpVisible.has(key)||!layer)continue;
  const col=cmpColors[key]||"#e6edf3";
  ctx.strokeStyle=col;ctx.fillStyle=col;ctx.lineWidth=key==="cad_original"?1.6:2.0;
  for(const poly of layer.polylines||[]){
   const pts=poly.points_xz||poly;
   if(pts.length<2)continue;
   ctx.beginPath();
   pts.forEach(([x,y],i)=>{const s=screen(x,y);if(i===0)ctx.moveTo(...s);else ctx.lineTo(...s)});
   ctx.stroke();
  }
  for(const pt of layer.points||[]){const [x,y]=screen(pt[0],pt[1]);ctx.fillRect(x-1.5,y-1.5,3,3)}
 }
}
for(const m of markers){if(plan&&m.floor!==plan.floor)continue;if(m.x_m===null||m.y_m===null)continue;const [x,y]=screen(m.x_m,m.y_m);ctx.fillStyle="#46d8ad";ctx.fillRect(x-5,y-5,10,10);ctx.font="12px system-ui";ctx.fillText(String(m.tag_id).padStart(3,"0"),x+8,y-7)}
}
function fitPlan(){const b=plan?plan.bounds:comparisonBounds();if(!b)return;size(pc);const [x,y,X,Y]=b;center=[(x+X)/2,(y+Y)/2];scale=.85*Math.min(pc.width/Math.max(X-x,.1),pc.height/Math.max(Y-y,.1));drawPlan()}
window.setPlanMarkers=m=>{markers=m;drawPlan()};
window.setPlanComparison=cmp=>{comparison=cmp;const box=$("cadCmpLayers");if(box&&cmp&&cmp.layers){box.replaceChildren();for(const [k,l] of Object.entries(cmp.layers)){const avail=Boolean((l.polylines&&l.polylines.length)||(l.points&&l.points.length));const lbl=document.createElement("label"),c=document.createElement("input");c.type="checkbox";c.checked=cmpVisible.has(k);c.disabled=!avail;c.onchange=()=>{if(c.checked)cmpVisible.add(k);else cmpVisible.delete(k);drawPlan()};lbl.style.color=cmpColors[k]||"#e6edf3";lbl.append(c,document.createTextNode(" "+(l.label||k)+(avail?"":" (empty)")));box.append(lbl)}}if(!plan)fitPlan();else drawPlan()};
async function listPlans(){try{const r=await request("/api/plans");$("planSelect").replaceChildren(...r.map(n=>new Option(n,n)));$("planInfo").textContent=r.length?"Choose a DXF":"No DXF in workspace plans directory."}catch(e){$("planInfo").textContent=e.message}}
$("planRefresh").onclick=listPlans;$("planFit").onclick=fitPlan;
$("planLoad").onclick=async()=>{try{const n=$("planSelect").value;if(!n)throw Error("Select DXF");const s=$("planScale").value;plan=await request("/api/plans/"+encodeURIComponent(n)+(s?"?meters_per_unit="+encodeURIComponent(s):""));layers=new Set(plan.layers);$("layerList").replaceChildren();for(const name of plan.layers){const label=document.createElement("label"),c=document.createElement("input");c.type="checkbox";c.checked=true;c.onchange=()=>{if(c.checked)layers.add(name);else layers.delete(name);drawPlan()};label.append(c,document.createTextNode(" "+name));$("layerList").append(label)}$("planInfo").textContent=plan.floor+" | "+plan.vertices+" vertices | "+plan.meters_per_unit+" m/unit | Skipped: "+JSON.stringify(plan.skipped);fitPlan()}catch(e){$("planInfo").textContent=e.message}};
pc.onpointerdown=e=>{if(!plan&&!comparison)return;const [x,y]=pointer(pc,e);drag={x,y,center:[...center],moved:false};pc.setPointerCapture(e.pointerId)};
pc.onpointermove=e=>{if(!drag)return;const [x,y]=pointer(pc,e);if(Math.hypot(x-drag.x,y-drag.y)>4)drag.moved=true;if(drag.moved){center=[drag.center[0]-(x-drag.x)/scale,drag.center[1]+(y-drag.y)/scale];drawPlan()}};
pc.onpointerup=e=>{if(!drag)return;const [x,y]=pointer(pc,e);if(!drag.moved&&$("placeMode").checked&&plan){const [wx,wy]=world(x,y);$("mx").value=wx.toFixed(4);$("my").value=wy.toFixed(4);$("floor").value=plan.floor;$("planInfo").textContent="Selected X "+wx.toFixed(3)+" m / Y "+wy.toFixed(3)+" m. Fill marker ID, measured width and height, then save."}drag=null};pc.onpointercancel=()=>{drag=null};
pc.addEventListener("wheel",e=>{if(!plan&&!comparison)return;e.preventDefault();const p=pointer(pc,e),before=world(...p);scale=Math.max(1e-8,Math.min(1e8,scale*Math.exp(-e.deltaY*.001)));const after=world(...p);center[0]+=before[0]-after[0];center[1]+=before[1]-after[1];drawPlan()},{passive:false});
$("tagID").addEventListener("change",()=>{const m=markers.find(t=>t.tag_id===Number($("tagID").value));if(!m)return;for(const [id,value] of Object.entries({tagSize:m.measured_size_m*1000,floor:m.floor,room:m.room,mx:m.x_m,my:m.y_m,mz:m.z_m,yaw:m.yaw_deg,markerNote:m.note}))$(id).value=value??""});
new ResizeObserver(drawPlan).observe(pc);
listPlans();

const canvas=$("cloudCanvas"),gl=canvas.getContext("webgl2",{antialias:false});
let currentJob=null, batches=[], orbit=[.7,.35], radius=4, focus=[0,0,0], loadVersion=0, mouse=null, program=null, attrib={}, uniforms={}, gridBuf=null, gridCount=0;
const palette=[[.23,.75,1],[1,.55,.26],[.44,.95,.56],[.88,.5,1],[1,.91,.35]];
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const msg=gl.getShaderInfoLog(s);gl.deleteShader(s);throw Error(msg)}return s}
function buildGrid(){
 const verts=[];const push=(x,y,z,r,g,b)=>verts.push(x,y,z,r,g,b);
 for(let i=-5;i<=5;i++){
  const c=i===0?.30:.16;
  push(i,0,-5,c,c,c);push(i,0,5,c,c,c);
  push(-5,0,i,c,c,c);push(5,0,i,c,c,c);
 }
 push(0,0,0,.95,.25,.25);push(1,0,0,.95,.25,.25);
 push(0,0,0,.25,.95,.35);push(0,1,0,.25,.95,.35);
 push(0,0,0,.25,.55,1.0);push(0,0,1,.25,.55,1.0);
 gridCount=verts.length/6;
 gridBuf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,gridBuf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(verts),gl.STATIC_DRAW);
}
function init(){if(!gl)throw Error("WebGL2 unavailable");const v=shader(gl.VERTEX_SHADER,`#version 300 es
in vec3 pos; in vec3 rgb; uniform vec3 eye; uniform vec3 right; uniform vec3 up; uniform vec3 forward; uniform float aspect; uniform float farPlane; uniform float nearPlane; uniform vec3 tint; uniform bool byScan; uniform float pointSize; out vec3 color;
void main(){vec3 d=pos-eye;float z=dot(d,forward);float x=dot(d,right);float y=dot(d,up);float f=1.7320508;gl_Position=vec4(x*f/aspect,y*f,((farPlane+nearPlane)*z-2.0*farPlane*nearPlane)/(farPlane-nearPlane),z);gl_PointSize=pointSize;color=byScan?tint:rgb;}`),f=shader(gl.FRAGMENT_SHADER,`#version 300 es
precision mediump float;in vec3 color;out vec4 outColor;void main(){outColor=vec4(color,1.0);}`);
program=gl.createProgram();gl.attachShader(program,v);gl.attachShader(program,f);gl.linkProgram(program);gl.deleteShader(v);gl.deleteShader(f);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
for(const a of ["pos","rgb"])attrib[a]=gl.getAttribLocation(program,a);
for(const u of ["eye","right","up","forward","aspect","farPlane","nearPlane","tint","byScan","pointSize"])uniforms[u]=gl.getUniformLocation(program,u);
gl.enable(gl.DEPTH_TEST);buildGrid()}
try{init()}catch(e){$("cloudInfo").textContent=e.message}
function clearBatches(){if(gl)for(const b of batches)gl.deleteBuffer(b.buffer);batches=[]}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function norm(a){const n=Math.hypot(...a);return a.map(v=>v/n)}
function cameraBasis(){const [a,b]=orbit,dir=[Math.cos(b)*Math.sin(a),Math.sin(b),Math.cos(b)*Math.cos(a)],eye=focus.map((v,i)=>v+radius*dir[i]),forward=dir.map(v=>-v),right=norm(cross(forward,[0,1,0])),up=cross(right,forward);return {eye,forward,right,up}}
function drawCloud(){if(!program)return;size(canvas);gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.035,.045,.055,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(program);
const {eye,forward,right,up}=cameraBasis();
for(const [k,v] of Object.entries({eye,right,up,forward}))gl.uniform3fv(uniforms[k],v);
gl.uniform1f(uniforms.aspect,canvas.width/canvas.height);gl.uniform1f(uniforms.nearPlane,Math.max(.0001,radius*.001));gl.uniform1f(uniforms.farPlane,Math.max(100,radius*100));
gl.uniform1f(uniforms.pointSize,Number($("cloudPointSize")?.value||3));
if(gridBuf){gl.bindBuffer(gl.ARRAY_BUFFER,gridBuf);for(const [key,offset] of [["pos",0],["rgb",12]]){gl.enableVertexAttribArray(attrib[key]);gl.vertexAttribPointer(attrib[key],3,gl.FLOAT,false,24,offset)}gl.uniform1i(uniforms.byScan,0);gl.drawArrays(gl.LINES,0,gridCount)}
gl.uniform1i(uniforms.byScan,$("cloudColor").checked?1:0);
for(const [i,b] of batches.entries()){gl.bindBuffer(gl.ARRAY_BUFFER,b.buffer);for(const [key,offset] of [["pos",0],["rgb",12]]){gl.enableVertexAttribArray(attrib[key]);gl.vertexAttribPointer(attrib[key],3,gl.FLOAT,false,24,offset)}gl.uniform3fv(uniforms.tint,palette[i%palette.length]);gl.drawArrays(gl.POINTS,0,b.count)}}
function fitCloud(){if(!batches.length){focus=[0,0,0];radius=4;drawCloud();return}const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const b of batches)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],b.lo[i]);hi[i]=Math.max(hi[i],b.hi[i])}focus=lo.map((v,i)=>(v+hi[i])/2);radius=Math.max(.1,Math.hypot(...hi.map((v,i)=>v-lo[i]))*1.15);drawCloud()}
function decodePoints(data){
 if(data.byteLength%15||data.byteLength>1500000)throw Error("Invalid preview size");
 const dv=new DataView(data),count=data.byteLength/15,arr=new Float32Array(count*6),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];let valid=0;
 for(let i=0;i<count;i++){const xyz=[0,4,8].map(off=>dv.getFloat32(i*15+off,true));if(!xyz.every(Number.isFinite))continue;for(let j=0;j<3;j++){arr[valid*6+j]=xyz[j];arr[valid*6+j+3]=dv.getUint8(i*15+12+j)/255;lo[j]=Math.min(lo[j],xyz[j]);hi[j]=Math.max(hi[j],xyz[j])}valid++}
 if(!valid)return null;
 const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,arr.subarray(0,valid*6),gl.STATIC_DRAW);
 return {buffer,count:valid,lo,hi};
}
async function loadSelectedJobClouds(){
 const id=++loadVersion,job=currentJob;const names=Array.from($("cloudSelect").selectedOptions,o=>o.value);
 if(!program||!job||names.length<1||names.length>5){$("cloudInfo").textContent="Select 1–5 available clouds.";return}
 clearBatches();drawCloud();$("cloudInfo").textContent="Loading sampled points...";
 try{for(const n of names){const r=await fetch("/api/jobs/"+job+"/preview/"+encodeURIComponent(n));if(!r.ok)throw Error("Preview failed: "+r.status);const data=await r.arrayBuffer();if(id!==loadVersion)return;const batch=decodePoints(data);if(batch)batches.push(batch)}fitCloud();$("cloudInfo").textContent=batches.reduce((n,b)=>n+b.count,0).toLocaleString()+" sampled points / "+batches.length+" scans"}catch(e){if(id===loadVersion){clearBatches();drawCloud();$("cloudInfo").textContent=e.message}}
}
window.setCloudJob=(job,names)=>{++loadVersion;currentJob=job;clearBatches();$("cloudSelect").replaceChildren(...names.map(n=>new Option(n,n)));for(const o of Array.from($("cloudSelect").options).slice(0,5))o.selected=true;loadSelectedJobClouds()};
window.previewScan=async name=>{
 if(!program)return;
 const id=++loadVersion;currentJob=null;clearBatches();drawCloud();$("cloudInfo").textContent="Sampling 3D points from "+name+"...";
 $("cloudCanvas").scrollIntoView({behavior:"smooth",block:"nearest"});
 try{const r=await fetch("/api/scans/"+encodeURIComponent(name)+"/preview");if(!r.ok){const err=await r.json().catch(()=>({}));throw Error(err.detail||("Preview failed: "+r.status))}const data=await r.arrayBuffer();if(id!==loadVersion)return;const batch=decodePoints(data);if(batch)batches.push(batch);fitCloud();$("cloudInfo").textContent=batches.reduce((n,b)=>n+b.count,0).toLocaleString()+" sampled points | single capture: "+name}catch(e){if(id===loadVersion){clearBatches();drawCloud();$("cloudInfo").textContent=e.message}}
};
$("cloudLoad").onclick=loadSelectedJobClouds;
$("cloudFit").onclick=fitCloud;$("cloudColor").onchange=drawCloud;
$("cloudPointSize")?.addEventListener("input",drawCloud);
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{mouse={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===2};canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!mouse)return;const dx=e.clientX-mouse.x,dy=e.clientY-mouse.y;if(mouse.pan){const c=cameraBasis(),s=radius*.002;focus=focus.map((v,i)=>v-dx*s*c.right[i]+dy*s*c.up[i])}else{orbit[0]-=dx*.008;orbit[1]=Math.max(-1.5,Math.min(1.5,orbit[1]+dy*.008))}mouse.x=e.clientX;mouse.y=e.clientY;drawCloud()};
canvas.onpointerup=canvas.onpointercancel=()=>{mouse=null};
canvas.addEventListener("wheel",e=>{e.preventDefault();radius=Math.max(.01,Math.min(1e6,radius*Math.exp(e.deltaY*.001)));drawCloud()},{passive:false});
new ResizeObserver(drawCloud).observe(canvas);
markerRefresh();
drawCloud();
})();
