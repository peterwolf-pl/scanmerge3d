/* Streaming preview for ScanMerge-generated GLB tiles with optional linear vertex colors. */
(()=>{
"use strict";
const $=id=>document.getElementById(id);
const canvas=$("sceneCanvas"),gl=canvas.getContext("webgl2",{antialias:false});
const info=$("sceneInfo"),BUDGET=128*1024*1024,MAX_TILE=32*1024*1024,MAX_TILES=32;
let manifest=null,name="",generation=0,cache=new Map(),resident=0,pending=null;
let focus=[0,0,0],orbit=[.7,.3],distance=5,extent=10,program=null,U={},A=-1,C=-1,drag=null;
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), sub=(a,b)=>a.map((v,i)=>v-b[i]);
const norm=a=>{const n=Math.hypot(...a);return a.map(v=>v/n)};
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s}
try{
 if(!gl)throw Error("WebGL2 unavailable");
 const v=shader(gl.VERTEX_SHADER,`#version 300 es
 in vec3 position; in vec4 vertexColor; out vec3 observedColor; uniform vec3 offset,eye,right,up,forward; uniform float aspect,nearZ,farZ;
 out vec3 viewPos;
 void main(){observedColor=vertexColor.rgb;vec3 d=position+offset-eye;float z=dot(d,forward);
 viewPos=vec3(dot(d,right),dot(d,up),z);
 gl_Position=vec4(viewPos.x*1.732/aspect,viewPos.y*1.732,((farZ+nearZ)*z-2.*farZ*nearZ)/(farZ-nearZ),z);}`);
 const f=shader(gl.FRAGMENT_SHADER,`#version 300 es
 precision highp float; in vec3 viewPos;in vec3 observedColor;uniform bool photographic;out vec4 color;
 void main(){vec3 n=normalize(cross(dFdx(viewPos),dFdy(viewPos)));
 float l=.28+.72*abs(dot(n,normalize(vec3(.4,.6,.7))));vec3 c=clamp(observedColor,0.,1.);vec3 srgb=mix(12.92*c,1.055*pow(c,vec3(1./2.4))-.055,step(vec3(.0031308),c));color=vec4(photographic?srgb:vec3(.72,.76,.80)*l,1.);}`);
 program=gl.createProgram();gl.attachShader(program,v);gl.attachShader(program,f);gl.linkProgram(program);
 gl.deleteShader(v);gl.deleteShader(f);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 A=gl.getAttribLocation(program,"position");C=gl.getAttribLocation(program,"vertexColor");for(const n of ["offset","eye","right","up","forward","aspect","nearZ","farZ","photographic"])U[n]=gl.getUniformLocation(program,n);
 gl.enable(gl.DEPTH_TEST);
}catch(e){info.textContent=e.message;return}
function drop(key){const a=cache.get(key);if(!a)return;gl.deleteBuffer(a.vbo);gl.deleteBuffer(a.ibo);if(a.cbo)gl.deleteBuffer(a.cbo);resident-=a.bytes;cache.delete(key)}
function clear(){for(const key of cache.keys())drop(key);if(pending)pending.controller.abort()}
function camera(){
 const d=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(canvas.clientWidth*d)),h=Math.max(1,Math.round(canvas.clientHeight*d));
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
 const [a,b]=orbit,dir=[Math.cos(b)*Math.sin(a),Math.sin(b),Math.cos(b)*Math.cos(a)];
 const eye=focus.map((v,i)=>v+distance*dir[i]),forward=dir.map(v=>-v),right=norm(cross(forward,[0,1,0])),up=cross(right,forward);
 return {eye,forward,right,up,aspect:w/h,near:Math.max(.001,distance*.0005),far:Math.max(20,distance+extent*4)};
}
function choose(c){
 if(!manifest)return [];
 const wanted=[];
 for(const t of manifest.tiles){
  const [lo,hi]=t.bounds_m,center=lo.map((v,i)=>(v+hi[i])/2),r=Math.hypot(...sub(hi,lo))/2,d=sub(center,c.eye),z=dot(d,c.forward);
  if(z+r<c.near||z-r>c.far||Math.abs(dot(d,c.right))>Math.max(0,z)*c.aspect/1.732+r*(1+c.aspect/1.732)||Math.abs(dot(d,c.up))>Math.max(0,z)/1.732+r*1.6)continue;
  const pixels=canvas.height*1.732*r/Math.max(c.near,z-r);
  const target=pixels<80?3:pixels<180?2:pixels<400?1:0;
  let candidates=t.levels.filter(l=>l.bytes<=MAX_TILE).sort((a,b)=>a.level-b.level);
  if(!candidates.length)continue;
  const level=candidates.find(l=>l.level>=target)||candidates[candidates.length-1];
  wanted.push({tile:t,level,z,pixels});
 }
 wanted.sort((a,b)=>b.pixels-a.pixels);
 let used=0;return wanted.filter(w=>{if(used+w.level.bytes>BUDGET)return false;used+=w.level.bytes;return true}).slice(0,MAX_TILES);
}
function decode(buffer){
 const dv=new DataView(buffer);
 if(buffer.byteLength<28||dv.getUint32(0,true)!==0x46546c67||dv.getUint32(4,true)!==2||dv.getUint32(8,true)!==buffer.byteLength)throw Error("Invalid GLB");
 const n=dv.getUint32(12,true),b=20+n;
 if(b+8>buffer.byteLength||dv.getUint32(16,true)!==0x4e4f534a||dv.getUint32(b+4,true)!==0x004e4942||b+8+dv.getUint32(b,true)!==buffer.byteLength)throw Error("Invalid GLB chunks");
 const j=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,n)));
 const node=j.nodes[0],p=j.meshes[0].primitives[0],v=j.accessors[p.attributes.POSITION],f=j.accessors[p.indices];
 if(v.componentType!==5126||v.type!=="VEC3"||f.componentType!==5125||f.type!=="SCALAR"||p.mode!==4||f.count%3)throw Error("Unsupported tile format");
 function view(a,width){const bv=j.bufferViews[a.bufferView],offset=(bv.byteOffset||0)+(a.byteOffset||0),size=a.count*width;
  if(bv.buffer!==0||bv.byteStride||!Number.isSafeInteger(offset)||!Number.isSafeInteger(size)||offset<0||size<=0||offset+size>dv.getUint32(b,true)||size>bv.byteLength)throw Error("Invalid buffer view");
  return b+8+offset;
 }
 const vertices=new Float32Array(buffer,view(v,12),v.count*3),indices=new Uint32Array(buffer,view(f,4),f.count);
 if(!vertices.every(Number.isFinite)||indices.some(i=>i>=v.count))throw Error("Invalid geometry");
 const offset=node.translation||[0,0,0];if(offset.length!==3||!offset.every(Number.isFinite))throw Error("Invalid origin");
 let colors=null;
 if(p.attributes.COLOR_0!==undefined){
  const c=j.accessors[p.attributes.COLOR_0];
  if(c.componentType!==5121||c.type!=="VEC4"||!c.normalized||c.count!==v.count)throw Error("Unsupported vertex colors");
  colors=new Uint8Array(buffer,view(c,4),c.count*4);
 }
 return {vertices,indices,offset,colors};
}
async function load(w,gen){
 const controller=new AbortController();pending={controller,key:w.level.uri};
 try{
  const r=await fetch("/api/scenes/"+encodeURIComponent(name)+"/asset/"+encodeURIComponent(w.level.uri),{signal:controller.signal});
  if(!r.ok)throw Error("Tile request failed: "+r.status);
  const buffer=await r.arrayBuffer();
  if(gen!==generation)return;
  if(buffer.byteLength!==w.level.bytes||buffer.byteLength>MAX_TILE)throw Error("Unexpected tile size");
  const a=decode(buffer),bytes=a.vertices.byteLength+a.indices.byteLength+(a.colors?a.colors.byteLength:0);
  if(resident+bytes>BUDGET)return;
  const vbo=gl.createBuffer(),ibo=gl.createBuffer(),cbo=a.colors?gl.createBuffer():null;
  gl.bindBuffer(gl.ARRAY_BUFFER,vbo);gl.bufferData(gl.ARRAY_BUFFER,a.vertices,gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,a.indices,gl.STATIC_DRAW);
  if(cbo){gl.bindBuffer(gl.ARRAY_BUFFER,cbo);gl.bufferData(gl.ARRAY_BUFFER,a.colors,gl.STATIC_DRAW)}
  if(gl.getError()!==gl.NO_ERROR){gl.deleteBuffer(vbo);gl.deleteBuffer(ibo);if(cbo)gl.deleteBuffer(cbo);throw Error("GPU allocation failed")}
  cache.set(w.level.uri,{vbo,ibo,cbo,bytes,count:a.indices.length,offset:a.offset});resident+=bytes;
 }catch(e){if(e.name!=="AbortError"&&gen===generation){info.textContent=e.message;failed.add(w.level.uri)}}
 finally{pending=null;schedule()}
}
let failed=new Set(),scheduled=false;
function schedule(){if(!scheduled){scheduled=true;requestAnimationFrame(()=>{scheduled=false;draw()})}}
function draw(){
 const c=camera(),wanted=choose(c),keys=new Set(wanted.map(w=>w.level.uri));
 for(const k of cache.keys())if(!keys.has(k))drop(k);
 if(pending&&!keys.has(pending.key))pending.controller.abort();
 gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.035,.045,.055,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(program);
 for(const k of ["eye","right","up","forward"])gl.uniform3fv(U[k],c[k]);
 gl.uniform1f(U.aspect,c.aspect);gl.uniform1f(U.nearZ,c.near);gl.uniform1f(U.farZ,c.far);
 let triangles=0;
 for(const w of wanted){const a=cache.get(w.level.uri);if(!a)continue;gl.uniform3fv(U.offset,a.offset);gl.bindBuffer(gl.ARRAY_BUFFER,a.vbo);gl.enableVertexAttribArray(A);gl.vertexAttribPointer(A,3,gl.FLOAT,false,0,0);if(a.cbo){gl.bindBuffer(gl.ARRAY_BUFFER,a.cbo);gl.enableVertexAttribArray(C);gl.vertexAttribPointer(C,4,gl.UNSIGNED_BYTE,true,0,0)}else{gl.disableVertexAttribArray(C);gl.vertexAttrib4f(C,1,1,1,1)}gl.uniform1i(U.photographic,a.cbo&&!$("sceneGeometryOnly").checked?1:0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,a.ibo);gl.drawElements(gl.TRIANGLES,a.count,gl.UNSIGNED_INT,0);triangles+=a.count/3}
 if(manifest)info.textContent=cache.size+" / "+wanted.length+" selected tiles | "+triangles.toLocaleString()+" triangles | "+(resident/1048576).toFixed(1)+" MiB GPU geometry"+(failed.size?" | Failed tiles: "+failed.size:"");
 const next=wanted.find(w=>!cache.has(w.level.uri)&&!failed.has(w.level.uri));if(next&&!pending)load(next,generation);
}
async function refresh(){try{const rows=await request("/api/scenes");$("sceneSelect").replaceChildren(...rows.map(s=>new Option([s.scene.building,s.scene.floor,s.scene.room,s.name].filter(Boolean).join(" / "),s.name)))}catch(e){info.textContent=e.message}}
function fit(){if(!manifest||!manifest.tiles.length)return;const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const t of manifest.tiles)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],t.bounds_m[0][i]);hi[i]=Math.max(hi[i],t.bounds_m[1][i])}focus=lo.map((v,i)=>(v+hi[i])/2);extent=Math.max(.1,Math.hypot(...sub(hi,lo)));distance=extent*1.3;schedule()}
$("sceneRefresh").onclick=refresh;
$("sceneLoad").onclick=async()=>{const gen=++generation;clear();manifest=null;failed.clear();name=$("sceneSelect").value;try{const m=await request("/api/scenes/"+encodeURIComponent(name));if(gen!==generation)return;manifest=m;fit()}catch(e){if(gen===generation)info.textContent=e.message}};
$("sceneFit").onclick=fit;
$("sceneGeometryOnly").onchange=schedule;
canvas.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,pan:e.shiftKey};canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(drag.pan){const c=camera(),s=distance*.002;focus=focus.map((v,i)=>v-dx*s*c.right[i]+dy*s*c.up[i])}else{orbit[0]-=dx*.008;orbit[1]=Math.max(-1.5,Math.min(1.5,orbit[1]+dy*.008))}drag.x=e.clientX;drag.y=e.clientY;schedule()};
canvas.onpointerup=canvas.onpointercancel=()=>{drag=null};
canvas.addEventListener("wheel",e=>{e.preventDefault();distance=Math.max(.05,Math.min(1e6,distance*Math.exp(e.deltaY*.001)));schedule()},{passive:false});
canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();generation++;clear();manifest=null;info.textContent="GPU context lost; reload Studio"});
new ResizeObserver(schedule).observe(canvas);refresh();schedule();
})();
