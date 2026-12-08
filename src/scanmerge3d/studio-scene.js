/* Streaming preview for ScanMerge room GLB tiles and composed Object Capture assets. */
(()=>{
"use strict";
const $=id=>document.getElementById(id);
const canvas=$("sceneCanvas"),gl=canvas.getContext("webgl2",{antialias:false});
const info=$("sceneInfo"),MAX_TILE=96*1024*1024,MAX_ITEMS=48;
let BUDGET=384*1024*1024,sseThresholdPx=2.5,prefetchTimer=null;
const IDENT=new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
let manifest=null,name="",generation=0,cache=new Map(),resident=0,pending=null;
let focus=[0,0,0],orbit=[.7,.3],distance=5,extent=10,program=null,U={},A=-1,C=-1,T_UV=-1,drag=null,gridBuf=null,gridCount=0;
const ANISO=gl?gl.getExtension("EXT_texture_filter_anisotropic"):null;
const MAX_ANISO=ANISO?gl.getParameter(ANISO.MAX_TEXTURE_MAX_ANISOTROPY_EXT):1;
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), sub=(a,b)=>a.map((v,i)=>v-b[i]);
const norm=a=>{const n=Math.hypot(...a);return a.map(v=>v/n)};
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function toColMajor(m){if(!m)return IDENT;return new Float32Array([m[0][0],m[1][0],m[2][0],m[3][0], m[0][1],m[1][1],m[2][1],m[3][1], m[0][2],m[1][2],m[2][2],m[3][2], m[0][3],m[1][3],m[2][3],m[3][3]])}
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s}
function buildGrid(){
 const verts=[];const push=(x,y,z,r,g,b)=>verts.push(x,y,z,r,g,b,1);
 for(let i=-5;i<=5;i++){
  const c=i===0?.30:.16;
  push(i,0,-5,c,c,c);push(i,0,5,c,c,c);
  push(-5,0,i,c,c,c);push(5,0,i,c,c,c);
 }
 push(0,0,0,.95,.25,.25);push(1,0,0,.95,.25,.25);
 push(0,0,0,.25,.95,.35);push(0,1,0,.25,.95,.35);
 push(0,0,0,.25,.55,1.0);push(0,0,1,.25,.55,1.0);
 gridCount=verts.length/7;
 gridBuf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,gridBuf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(verts),gl.STATIC_DRAW);
}
try{
 if(!gl)throw Error("WebGL2 unavailable");
 const v=shader(gl.VERTEX_SHADER,`#version 300 es
 in vec3 position; in vec4 vertexColor; in vec2 texCoord;
 out vec3 observedColor; out vec2 vUv; out vec3 viewPos;
 uniform vec3 offset,eye,right,up,forward; uniform mat4 modelMatrix; uniform float aspect,nearZ,farZ;
 void main(){
  observedColor=vertexColor.rgb; vUv=texCoord;
  vec4 wp=modelMatrix*vec4(position,1.);
  vec3 d=wp.xyz+offset-eye; float z=dot(d,forward);
  viewPos=vec3(dot(d,right),dot(d,up),z);
  gl_Position=vec4(viewPos.x*1.732/aspect,viewPos.y*1.732,((farZ+nearZ)*z-2.*farZ*nearZ)/(farZ-nearZ),z);
 }`);
 const f=shader(gl.FRAGMENT_SHADER,`#version 300 es
 precision highp float; in vec3 viewPos;in vec3 observedColor;in vec2 vUv;
 uniform int renderMode; uniform sampler2D tex; uniform vec3 baseColor; out vec4 color;
 void main(){
  if(renderMode==2){color=vec4(observedColor,1.);return;}
  if(renderMode==3){color=vec4(texture(tex,vUv).rgb,1.);return;}
  vec3 n=normalize(cross(dFdx(viewPos),dFdy(viewPos)));
  float l=.28+.72*abs(dot(n,normalize(vec3(.4,.6,.7))));
  vec3 c=clamp(observedColor,0.,1.);
  vec3 srgb=mix(12.92*c,1.055*pow(c,vec3(1./2.4))-.055,step(vec3(.0031308),c));
  color=vec4(renderMode==1?srgb:baseColor*l,1.);
 }`);
 program=gl.createProgram();gl.attachShader(program,v);gl.attachShader(program,f);gl.linkProgram(program);
 gl.deleteShader(v);gl.deleteShader(f);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 A=gl.getAttribLocation(program,"position");C=gl.getAttribLocation(program,"vertexColor");T_UV=gl.getAttribLocation(program,"texCoord");
 for(const n of ["offset","eye","right","up","forward","modelMatrix","aspect","nearZ","farZ","renderMode","tex","baseColor"])U[n]=gl.getUniformLocation(program,n);
 gl.enable(gl.DEPTH_TEST);buildGrid();
}catch(e){info.textContent=e.message;return}
function drop(key){
 const a=cache.get(key);if(!a)return;
 for(const p of a.primitives){gl.deleteBuffer(p.vbo);gl.deleteBuffer(p.ibo);if(p.cbo)gl.deleteBuffer(p.cbo);if(p.tbo)gl.deleteBuffer(p.tbo)}
 for(const t of a.textures)if(t)gl.deleteTexture(t);
 resident-=a.bytes;cache.delete(key);
}
function clear(){for(const key of cache.keys())drop(key);if(pending)pending.controller.abort()}
function camera(){
 const d=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(canvas.clientWidth*d)),h=Math.max(1,Math.round(canvas.clientHeight*d));
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
 const [a,b]=orbit,dir=[Math.cos(b)*Math.sin(a),Math.sin(b),Math.cos(b)*Math.cos(a)];
 const eye=focus.map((v,i)=>v+distance*dir[i]),forward=dir.map(v=>-v),right=norm(cross(forward,[0,1,0])),up=cross(right,forward);
 return {eye,forward,right,up,aspect:w/h,near:Math.max(.001,distance*.0005),far:Math.max(20,distance+extent*4)};
}
function inFrustum(bounds,c){
 const [lo,hi]=bounds,center=lo.map((v,i)=>(v+hi[i])/2),r=Math.hypot(...sub(hi,lo))/2,d=sub(center,c.eye),z=dot(d,c.forward);
 if(z+r<c.near||z-r>c.far||Math.abs(dot(d,c.right))>Math.max(0,z)*c.aspect/1.732+r*(1+c.aspect/1.732)||Math.abs(dot(d,c.up))>Math.max(0,z)/1.732+r*1.6)return null;
 return {r,z,pixels:canvas.height*1.732*r/Math.max(c.near,z-r)};
}
function choose(c){
 if(!manifest)return [];
 const wanted=[],prefetch=[];
 for(const t of manifest.tiles||[]){
  const f=inFrustum(t.bounds_m,c);
  const candidates=t.levels.filter(l=>l.bytes<=MAX_TILE).sort((a,b)=>a.level-b.level);
  if(!candidates.length)continue;
  if(!f){prefetch.push({uri:candidates[candidates.length-1].uri,bytes:candidates[candidates.length-1].bytes});continue;}
  let picked=candidates[0];
  for(let i=candidates.length-1;i>=0;i--){
   const lv=candidates[i],gErr=lv.geometric_error_m!=null?lv.geometric_error_m:(0.005*Math.pow(2,lv.level));
   const ssePx=(canvas.height*1.732*gErr)/Math.max(c.near,f.z-f.r);
   if(ssePx<=sseThresholdPx){picked=lv;break;}
  }
  wanted.push({kind:"tile",level:picked,z:f.z,pixels:f.pixels,matrix:IDENT});
 }
 const showObjs=$("sceneShowObjects")?$("sceneShowObjects").checked:true;
 if(showObjs){
  for(const o of manifest.objects||[]){
   if(o.bytes>MAX_TILE)continue;
   const f=inFrustum(o.bounds_m,c);if(!f)continue;
   wanted.push({kind:"object",level:{uri:o.uri,bytes:o.bytes,level:0},z:f.z,pixels:f.pixels+1e6,matrix:toColMajor(o.T_reference_model)});
  }
 }
 wanted.sort((a,b)=>b.pixels-a.pixels);
 let used=0;
 const selected=wanted.filter(w=>{if(used+w.level.bytes>BUDGET)return false;used+=w.level.bytes;return true}).slice(0,MAX_ITEMS);
 wanted._prefetch=prefetch.slice(0,2);
 return selected;
}
function decode(buffer){
 const dv=new DataView(buffer);
 if(buffer.byteLength<28||dv.getUint32(0,true)!==0x46546c67||dv.getUint32(4,true)!==2||dv.getUint32(8,true)!==buffer.byteLength)throw Error("Invalid GLB");
 const n=dv.getUint32(12,true),b=20+n;
 if(b+8>buffer.byteLength||dv.getUint32(16,true)!==0x4e4f534a||dv.getUint32(b+4,true)!==0x004e4942||b+8+dv.getUint32(b,true)!==buffer.byteLength)throw Error("Invalid GLB chunks");
 const j=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,n)));
 const node=(j.nodes&&j.nodes[0])||{};
 const offset=node.translation||[0,0,0];if(offset.length!==3||!offset.every(Number.isFinite))throw Error("Invalid origin");
 function view(a,width){const bv=j.bufferViews[a.bufferView],offsetBv=(bv.byteOffset||0)+(a.byteOffset||0),size=a.count*width;
  if(bv.buffer!==0||bv.byteStride||!Number.isSafeInteger(offsetBv)||!Number.isSafeInteger(size)||offsetBv<0||size<=0||offsetBv+size>dv.getUint32(b,true)||size>bv.byteLength)throw Error("Invalid buffer view");
  return b+8+offsetBv;
 }
 const images=[];
 for(const im of j.images||[]){
  if(im.bufferView===undefined){images.push(null);continue}
  const bv=j.bufferViews[im.bufferView],off=bv.byteOffset||0,sz=bv.byteLength;
  if(bv.buffer!==0||!Number.isSafeInteger(off)||!Number.isSafeInteger(sz)||off<0||sz<=0||off+sz>dv.getUint32(b,true))throw Error("Invalid image view");
  images.push({bytes:new Uint8Array(buffer,b+8+off,sz),mime:im.mimeType||"image/png"});
 }
 const primitives=[];
 for(const mesh of j.meshes||[]){
  for(const p of mesh.primitives||[]){
   if(p.mode!==undefined&&p.mode!==4)continue;
   const v=j.accessors[p.attributes.POSITION],f=j.accessors[p.indices];
   if(!v||!f||v.componentType!==5126||v.type!=="VEC3"||f.componentType!==5125||f.type!=="SCALAR"||f.count%3)throw Error("Unsupported GLB primitive");
   const vertices=new Float32Array(buffer,view(v,12),v.count*3),indices=new Uint32Array(buffer,view(f,4),f.count);
   if(!vertices.every(Number.isFinite)||indices.some(i=>i>=v.count))throw Error("Invalid geometry");
   let colors=null,uvs=null,imgIdx=-1,factor=[.72,.76,.80];
   if(p.attributes.COLOR_0!==undefined){
    const c=j.accessors[p.attributes.COLOR_0];
    if(c.componentType!==5121||c.type!=="VEC4"||!c.normalized||c.count!==v.count)throw Error("Unsupported vertex colors");
    colors=new Uint8Array(buffer,view(c,4),c.count*4);
   }
   if(p.attributes.TEXCOORD_0!==undefined){
    const t=j.accessors[p.attributes.TEXCOORD_0];
    if(t.componentType!==5126||t.type!=="VEC2"||t.count!==v.count)throw Error("Unsupported UVs");
    uvs=new Float32Array(buffer,view(t,8),t.count*2);
   }
   if(p.material!==undefined&&j.materials&&j.materials[p.material]){
    const pbr=j.materials[p.material].pbrMetallicRoughness||{};
    if(Array.isArray(pbr.baseColorFactor)&&pbr.baseColorFactor.length>=3)factor=pbr.baseColorFactor.slice(0,3);
    if(pbr.baseColorTexture&&j.textures&&j.textures[pbr.baseColorTexture.index]){
     const src=j.textures[pbr.baseColorTexture.index].source;
     if(src!==undefined&&images[src])imgIdx=src;
    }
   }
   primitives.push({vertices,indices,colors,uvs,imgIdx,factor});
  }
 }
 return {primitives,images,offset};
}
async function load(w,gen){
 const controller=new AbortController();pending={controller,key:w.level.uri};
 let bitmaps=[];
 try{
  const r=await fetch("/api/scenes/"+encodeURIComponent(name)+"/asset/"+encodeURIComponent(w.level.uri),{signal:controller.signal});
  if(!r.ok)throw Error("Asset request failed: "+r.status);
  const buffer=await r.arrayBuffer();
  if(gen!==generation)return;
  if(buffer.byteLength!==w.level.bytes||buffer.byteLength>MAX_TILE)throw Error("Unexpected asset size");
  const a=decode(buffer);
  bitmaps=await Promise.all(a.images.map(im=>im?createImageBitmap(new Blob([im.bytes],{type:im.mime})):Promise.resolve(null)));
  if(gen!==generation){bitmaps.forEach(b=>b&&b.close());return}
  let bytes=0;
  for(const p of a.primitives)bytes+=p.vertices.byteLength+p.indices.byteLength+(p.colors?p.colors.byteLength:0)+(p.uvs?p.uvs.byteLength:0);
  for(const b of bitmaps)if(b)bytes+=b.width*b.height*4;
  if(resident+bytes>BUDGET){bitmaps.forEach(b=>b&&b.close());return}
  const textures=bitmaps.map(bmp=>{
   if(!bmp)return null;
   const tex=gl.createTexture();
   gl.bindTexture(gl.TEXTURE_2D,tex);
   gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bmp);
   bmp.close();
   gl.generateMipmap(gl.TEXTURE_2D);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
   if(ANISO)gl.texParameterf(gl.TEXTURE_2D,ANISO.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(8,MAX_ANISO));
   return tex;
  });
  bitmaps=[];
  const primitives=a.primitives.map(p=>{
   const vbo=gl.createBuffer(),ibo=gl.createBuffer(),cbo=p.colors?gl.createBuffer():null,tbo=p.uvs?gl.createBuffer():null;
   gl.bindBuffer(gl.ARRAY_BUFFER,vbo);gl.bufferData(gl.ARRAY_BUFFER,p.vertices,gl.STATIC_DRAW);
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,p.indices,gl.STATIC_DRAW);
   if(cbo){gl.bindBuffer(gl.ARRAY_BUFFER,cbo);gl.bufferData(gl.ARRAY_BUFFER,p.colors,gl.STATIC_DRAW)}
   if(tbo){gl.bindBuffer(gl.ARRAY_BUFFER,tbo);gl.bufferData(gl.ARRAY_BUFFER,p.uvs,gl.STATIC_DRAW)}
   return {vbo,ibo,cbo,tbo,imgIdx:p.imgIdx,factor:p.factor,count:p.indices.length};
  });
  cache.set(w.level.uri,{primitives,textures,bytes,offset:a.offset,matrix:w.matrix,kind:w.kind});resident+=bytes;
 }catch(e){bitmaps.forEach(b=>b&&b.close());if(e.name!=="AbortError"&&gen===generation){info.textContent=e.message;failed.add(w.level.uri)}}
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
 if(gridBuf){
  gl.uniformMatrix4fv(U.modelMatrix,false,IDENT);
  gl.uniform3fv(U.offset,[0,0,0]);gl.uniform1i(U.renderMode,2);
  gl.bindBuffer(gl.ARRAY_BUFFER,gridBuf);
  gl.enableVertexAttribArray(A);gl.vertexAttribPointer(A,3,gl.FLOAT,false,28,0);
  gl.enableVertexAttribArray(C);gl.vertexAttribPointer(C,4,gl.FLOAT,false,28,12);
  if(T_UV>=0)gl.disableVertexAttribArray(T_UV);
  gl.drawArrays(gl.LINES,0,gridCount);
 }
 let triangles=0,objLoaded=0;
 const geomOnly=$("sceneGeometryOnly").checked;
 for(const w of wanted){
  const a=cache.get(w.level.uri);if(!a)continue;
  if(w.kind==="object")objLoaded++;
  gl.uniformMatrix4fv(U.modelMatrix,false,w.matrix);
  gl.uniform3fv(U.offset,a.offset);
  for(const p of a.primitives){
   gl.bindBuffer(gl.ARRAY_BUFFER,p.vbo);gl.enableVertexAttribArray(A);gl.vertexAttribPointer(A,3,gl.FLOAT,false,0,0);
   const tex=p.imgIdx>=0?a.textures[p.imgIdx]:null;
   if(tex&&p.tbo&&!geomOnly){
    gl.disableVertexAttribArray(C);gl.vertexAttrib4f(C,1,1,1,1);
    gl.bindBuffer(gl.ARRAY_BUFFER,p.tbo);gl.enableVertexAttribArray(T_UV);gl.vertexAttribPointer(T_UV,2,gl.FLOAT,false,0,0);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,tex);gl.uniform1i(U.tex,0);
    gl.uniform1i(U.renderMode,3);
   }else{
    if(T_UV>=0)gl.disableVertexAttribArray(T_UV);
    if(p.cbo){gl.bindBuffer(gl.ARRAY_BUFFER,p.cbo);gl.enableVertexAttribArray(C);gl.vertexAttribPointer(C,4,gl.UNSIGNED_BYTE,true,0,0)}
    else{gl.disableVertexAttribArray(C);gl.vertexAttrib4f(C,1,1,1,1)}
    gl.uniform3fv(U.baseColor,p.factor||[.72,.76,.80]);
    gl.uniform1i(U.renderMode,p.cbo&&!geomOnly?1:0);
   }
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,p.ibo);gl.drawElements(gl.TRIANGLES,p.count,gl.UNSIGNED_INT,0);triangles+=p.count/3;
  }
 }
 if(manifest){
  const objTotal=(manifest.objects||[]).length;
  const objTxt=objTotal?(" | "+objLoaded+"/"+objTotal+" Object Capture models"):"";
  info.textContent=cache.size+" / "+wanted.length+" assets"+objTxt+" | "+triangles.toLocaleString()+" triangles | "+(resident/1048576).toFixed(1)+" MiB GPU"+(failed.size?" | Failed: "+failed.size:"");
 }
 const next=wanted.find(w=>!cache.has(w.level.uri)&&!failed.has(w.level.uri));
 if(next&&!pending){load(next,generation);}
 else if(!next&&!pending&&wanted._prefetch&&wanted._prefetch.length&&!prefetchTimer){
  const bg=wanted._prefetch.find(p=>!cache.has(p.uri)&&!failed.has(p.uri));
  if(bg){prefetchTimer=setTimeout(()=>{prefetchTimer=null;if(!pending&&manifest)fetch("/api/scenes/"+encodeURIComponent(name)+"/asset/"+encodeURIComponent(bg.uri)).catch(()=>{});},350);}
 }
}
window.setStreamStreamingBudgetMiB=mib=>{BUDGET=Math.max(32,Number(mib)||384)*1024*1024;schedule();};
window.setStreamSsePx=px=>{sseThresholdPx=Math.max(0.5,Number(px)||2.5);schedule();};
async function refresh(){try{const rows=await request("/api/scenes");const sel=$("sceneSelect");if(!rows.length){sel.replaceChildren(new Option("No TSDF scenes built yet — reconstruct below",""));if(!manifest)info.textContent="No TSDF 3D scenes yet. Use 'Surface reconstruction & streaming' below to build one.";return}sel.replaceChildren(...rows.map(s=>new Option(([s.scene.building,s.scene.floor,s.scene.room,s.name].filter(Boolean).join(" / "))+(s.objects?` (+${s.objects} obj)`:""),s.name)));if(!manifest&&!name)await loadScene(rows[0].name)}catch(e){info.textContent=e.message}}
function fit(){
 if(!manifest)return;
 const boxes=[...(manifest.tiles||[]).map(t=>t.bounds_m),...(manifest.objects||[]).map(o=>o.bounds_m)];
 if(!boxes.length)return;
 const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(const b of boxes)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],b[0][i]);hi[i]=Math.max(hi[i],b[1][i])}
 focus=lo.map((v,i)=>(v+hi[i])/2);extent=Math.max(.1,Math.hypot(...sub(hi,lo)));distance=extent*1.3;schedule();
}
async function loadScene(sceneName){const gen=++generation;clear();manifest=null;failed.clear();name=sceneName;if(!name){info.textContent="No TSDF 3D scene selected — build one below.";$("recRun")?.scrollIntoView({behavior:"smooth",block:"nearest"});return}try{const m=await request("/api/scenes/"+encodeURIComponent(name));if(gen!==generation)return;manifest=m;fit()}catch(e){if(gen===generation)info.textContent=e.message}}
window.loadSceneByName=async sceneName=>{await refresh();$("sceneSelect").value=sceneName;await loadScene(sceneName)};
$("sceneRefresh").onclick=refresh;
$("sceneLoad").onclick=()=>loadScene($("sceneSelect").value);
$("sceneFit").onclick=fit;
$("sceneGeometryOnly").onchange=schedule;
if($("sceneShowObjects"))$("sceneShowObjects").onchange=schedule;
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===2};canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(drag.pan){const c=camera(),s=distance*.002;focus=focus.map((v,i)=>v-dx*s*c.right[i]+dy*s*c.up[i])}else{orbit[0]-=dx*.008;orbit[1]=Math.max(-1.5,Math.min(1.5,orbit[1]+dy*.008))}drag.x=e.clientX;drag.y=e.clientY;schedule()};
canvas.onpointerup=canvas.onpointercancel=()=>{drag=null};
canvas.addEventListener("wheel",e=>{e.preventDefault();distance=Math.max(.05,Math.min(1e6,distance*Math.exp(e.deltaY*.001)));schedule()},{passive:false});
canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();generation++;clear();manifest=null;info.textContent="GPU context lost; reload Studio"});
new ResizeObserver(schedule).observe(canvas);refresh();schedule();
})();
