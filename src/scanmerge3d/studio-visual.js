/* Local-only canvas and WebGL preview. No CDN dependencies. */
(()=>{
"use strict";
const $=id=>document.getElementById(id);
const pc=$("planCanvas"),ctx=pc.getContext("2d");
let plan=null, markers=[], layers=new Set(), scale=1, center=[0,0], drag=null;
function size(c){const d=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(c.clientWidth*d)),h=Math.max(1,Math.round(c.clientHeight*d));if(c.width!==w||c.height!==h){c.width=w;c.height=h}return [w,h]}
function screen(x,y){return [(x-center[0])*scale+pc.width/2,(center[1]-y)*scale+pc.height/2]}
function world(x,y){return [(x-pc.width/2)/scale+center[0],center[1]-(y-pc.height/2)/scale]}
function pointer(c,e){const r=c.getBoundingClientRect();return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]}
function drawPlan(){size(pc);ctx.clearRect(0,0,pc.width,pc.height);if(!plan)return;
ctx.strokeStyle="#a5a9ae";ctx.lineWidth=1.2;
for(const p of plan.polylines){if(!layers.has(p.layer))continue;ctx.beginPath();p.points.forEach(([x,y],i)=>{const s=screen(x,y);if(i===0)ctx.moveTo(...s);else ctx.lineTo(...s)});ctx.stroke()}
for(const m of markers){if(m.floor!==plan.floor||m.x_m===null||m.y_m===null)continue;const [x,y]=screen(m.x_m,m.y_m);ctx.fillStyle="#46d8ad";ctx.fillRect(x-5,y-5,10,10);ctx.font="12px system-ui";ctx.fillText(String(m.tag_id).padStart(3,"0"),x+8,y-7)}
}
function fitPlan(){if(!plan)return;size(pc);const [x,y,X,Y]=plan.bounds;center=[(x+X)/2,(y+Y)/2];scale=.85*Math.min(pc.width/Math.max(X-x,.1),pc.height/Math.max(Y-y,.1));drawPlan()}
window.setPlanMarkers=m=>{markers=m;drawPlan()};
async function listPlans(){try{const r=await request("/api/plans");$("planSelect").replaceChildren(...r.map(n=>new Option(n,n)));$("planInfo").textContent=r.length?"Choose a DXF":"No DXF in workspace plans directory."}catch(e){$("planInfo").textContent=e.message}}
$("planRefresh").onclick=listPlans;$("planFit").onclick=fitPlan;
$("planLoad").onclick=async()=>{try{const n=$("planSelect").value;if(!n)throw Error("Select DXF");const s=$("planScale").value;plan=await request("/api/plans/"+encodeURIComponent(n)+(s?"?meters_per_unit="+encodeURIComponent(s):""));layers=new Set(plan.layers);$("layerList").replaceChildren();for(const name of plan.layers){const label=document.createElement("label"),c=document.createElement("input");c.type="checkbox";c.checked=true;c.onchange=()=>{if(c.checked)layers.add(name);else layers.delete(name);drawPlan()};label.append(c,document.createTextNode(" "+name));$("layerList").append(label)}$("planInfo").textContent=plan.floor+" | "+plan.vertices+" vertices | "+plan.meters_per_unit+" m/unit | Skipped: "+JSON.stringify(plan.skipped);fitPlan()}catch(e){$("planInfo").textContent=e.message}};
pc.onpointerdown=e=>{if(!plan)return;const [x,y]=pointer(pc,e);drag={x,y,center:[...center],moved:false};pc.setPointerCapture(e.pointerId)};
pc.onpointermove=e=>{if(!drag)return;const [x,y]=pointer(pc,e);if(Math.hypot(x-drag.x,y-drag.y)>4)drag.moved=true;if(drag.moved){center=[drag.center[0]-(x-drag.x)/scale,drag.center[1]+(y-drag.y)/scale];drawPlan()}};
pc.onpointerup=e=>{if(!drag)return;const [x,y]=pointer(pc,e);if(!drag.moved&&$("placeMode").checked&&plan){const [wx,wy]=world(x,y);$("mx").value=wx.toFixed(4);$("my").value=wy.toFixed(4);$("floor").value=plan.floor;$("planInfo").textContent="Selected X "+wx.toFixed(3)+" m / Y "+wy.toFixed(3)+" m. Fill marker ID, measured width and height, then save."}drag=null};pc.onpointercancel=()=>{drag=null};
pc.addEventListener("wheel",e=>{if(!plan)return;e.preventDefault();const p=pointer(pc,e),before=world(...p);scale=Math.max(1e-8,Math.min(1e8,scale*Math.exp(-e.deltaY*.001)));const after=world(...p);center[0]+=before[0]-after[0];center[1]+=before[1]-after[1];drawPlan()},{passive:false});
$("tagID").addEventListener("change",()=>{const m=markers.find(t=>t.tag_id===Number($("tagID").value));if(!m)return;for(const [id,value] of Object.entries({tagSize:m.measured_size_m*1000,floor:m.floor,room:m.room,mx:m.x_m,my:m.y_m,mz:m.z_m,yaw:m.yaw_deg,markerNote:m.note}))$(id).value=value??""});
new ResizeObserver(drawPlan).observe(pc);
listPlans();

const canvas=$("cloudCanvas"),gl=canvas.getContext("webgl2",{antialias:false});
let currentJob=null, batches=[], orbit=[.7,.35], radius=3, focus=[0,0,0], loadVersion=0, mouse=null, program=null, attrib={}, uniforms={};
const palette=[[.23,.75,1],[1,.55,.26],[.44,.95,.56],[.88,.5,1],[1,.91,.35]];
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const msg=gl.getShaderInfoLog(s);gl.deleteShader(s);throw Error(msg)}return s}
function init(){if(!gl)throw Error("WebGL2 unavailable");const v=shader(gl.VERTEX_SHADER,`#version 300 es
in vec3 pos; in vec3 rgb; uniform vec3 eye; uniform vec3 right; uniform vec3 up; uniform vec3 forward; uniform float aspect; uniform float farPlane; uniform float nearPlane; uniform vec3 tint; uniform bool byScan; out vec3 color;
void main(){vec3 d=pos-eye;float z=dot(d,forward);float x=dot(d,right);float y=dot(d,up);float f=1.7320508;gl_Position=vec4(x*f/aspect,y*f,((farPlane+nearPlane)*z-2.0*farPlane*nearPlane)/(farPlane-nearPlane),z);gl_PointSize=2.0;color=byScan?tint:rgb;}`),f=shader(gl.FRAGMENT_SHADER,`#version 300 es
precision mediump float;in vec3 color;out vec4 outColor;void main(){outColor=vec4(color,1.0);}`);
program=gl.createProgram();gl.attachShader(program,v);gl.attachShader(program,f);gl.linkProgram(program);gl.deleteShader(v);gl.deleteShader(f);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
for(const a of ["pos","rgb"])attrib[a]=gl.getAttribLocation(program,a);
for(const u of ["eye","right","up","forward","aspect","farPlane","nearPlane","tint","byScan"])uniforms[u]=gl.getUniformLocation(program,u);
gl.enable(gl.DEPTH_TEST)}
try{init()}catch(e){$("cloudInfo").textContent=e.message}
function clearBatches(){if(gl)for(const b of batches)gl.deleteBuffer(b.buffer);batches=[]}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function norm(a){const n=Math.hypot(...a);return a.map(v=>v/n)}
function drawCloud(){if(!program)return;size(canvas);gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.035,.045,.055,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(program);
const [a,b]=orbit,dir=[Math.cos(b)*Math.sin(a),Math.sin(b),Math.cos(b)*Math.cos(a)],eye=focus.map((v,i)=>v+radius*dir[i]),forward=dir.map(v=>-v),right=norm(cross(forward,[0,1,0])),up=cross(right,forward);
for(const [k,v] of Object.entries({eye,right,up,forward}))gl.uniform3fv(uniforms[k],v);
gl.uniform1f(uniforms.aspect,canvas.width/canvas.height);gl.uniform1f(uniforms.nearPlane,Math.max(.0001,radius*.001));gl.uniform1f(uniforms.farPlane,Math.max(100,radius*100));gl.uniform1i(uniforms.byScan,$("cloudColor").checked?1:0);
for(const [i,b] of batches.entries()){gl.bindBuffer(gl.ARRAY_BUFFER,b.buffer);for(const [key,offset] of [["pos",0],["rgb",12]]){gl.enableVertexAttribArray(attrib[key]);gl.vertexAttribPointer(attrib[key],3,gl.FLOAT,false,24,offset)}gl.uniform3fv(uniforms.tint,palette[i%palette.length]);gl.drawArrays(gl.POINTS,0,b.count)}}
function fitCloud(){if(!batches.length){drawCloud();return}const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const b of batches)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],b.lo[i]);hi[i]=Math.max(hi[i],b.hi[i])}focus=lo.map((v,i)=>(v+hi[i])/2);radius=Math.max(.1,Math.hypot(...hi.map((v,i)=>v-lo[i]))*1.25);drawCloud()}
window.setCloudJob=(job,names)=>{++loadVersion;currentJob=job;clearBatches();$("cloudSelect").replaceChildren(...names.map(n=>new Option(n,n)));for(const o of Array.from($("cloudSelect").options).slice(0,5))o.selected=true;$("cloudInfo").textContent="Select clouds and display.";drawCloud()};
$("cloudLoad").onclick=async()=>{const id=++loadVersion,job=currentJob;const names=Array.from($("cloudSelect").selectedOptions,o=>o.value);if(!program||!job||names.length<1||names.length>5){$("cloudInfo").textContent="Select 1–5 available clouds.";return}clearBatches();drawCloud();$("cloudInfo").textContent="Loading sampled points...";
try{for(const n of names){const r=await fetch("/api/jobs/"+job+"/preview/"+encodeURIComponent(n));if(!r.ok)throw Error("Preview failed: "+r.status);const data=await r.arrayBuffer();if(id!==loadVersion)return;if(data.byteLength%15||data.byteLength>1500000)throw Error("Invalid preview size");const dv=new DataView(data),count=data.byteLength/15,arr=new Float32Array(count*6),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];let valid=0;for(let i=0;i<count;i++){const xyz=[0,4,8].map(off=>dv.getFloat32(i*15+off,true));if(!xyz.every(Number.isFinite))continue;for(let j=0;j<3;j++){arr[valid*6+j]=xyz[j];arr[valid*6+j+3]=dv.getUint8(i*15+12+j)/255;lo[j]=Math.min(lo[j],xyz[j]);hi[j]=Math.max(hi[j],xyz[j])}valid++}if(!valid)continue;const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,arr.subarray(0,valid*6),gl.STATIC_DRAW);batches.push({buffer,count:valid,lo,hi})}fitCloud();$("cloudInfo").textContent=batches.reduce((n,b)=>n+b.count,0).toLocaleString()+" sampled points / "+batches.length+" scans"}catch(e){if(id===loadVersion){clearBatches();drawCloud();$("cloudInfo").textContent=e.message}}};
$("cloudFit").onclick=fitCloud;$("cloudColor").onchange=drawCloud;
canvas.onpointerdown=e=>{mouse=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!mouse)return;orbit[0]-=(e.clientX-mouse[0])*.008;orbit[1]=Math.max(-1.5,Math.min(1.5,orbit[1]+(e.clientY-mouse[1])*.008));mouse=[e.clientX,e.clientY];drawCloud()};canvas.onpointerup=canvas.onpointercancel=()=>{mouse=null};
canvas.addEventListener("wheel",e=>{e.preventDefault();radius=Math.max(.01,Math.min(1e6,radius*Math.exp(e.deltaY*.001)));drawCloud()},{passive:false});
new ResizeObserver(drawCloud).observe(canvas);
markerRefresh();
drawCloud();
})();
