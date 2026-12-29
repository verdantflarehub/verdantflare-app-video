(()=>{
"use strict";
const $=id=>document.getElementById(id),paths={clock:'M3 12a9 9 0 1 0 2-6M3 3v6h6M12 7v5l3 2',play:'M6 4l13 8-13 8z',pause:'M8 5v14M16 5v14',back:'M5 5v14M19 5 8 12l11 7z',next:'M19 5v14M5 5l11 7-11 7z',mute:'M3 9h4l5-5v16l-5-5H3zM16 10l5 5M21 10l-5 5',sound:'M3 9h4l5-5v16l-5-5H3zM16 8q4 4 0 8M19 5q7 7 0 14',expand:'M4 9V4h5M15 4h5v5M4 15v5h5M15 20h5v-5',spark:'M10 3q1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9M19 2v6M16 5h6',download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',close:'M5 5l14 14M19 5 5 19',right:'M9 5l7 7-7 7'}
function icon(k){return '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[k]+'"/></svg>'}
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)))
const host=window.$wujie?.props, sdk=host?.appSDK||host?.sdk||window.AppSDK||window.__VF_APP_SDK__;
const src=$("src"),dst=$("dst"),project=$("project"),recent=$("recent");
const states={succeeded:"已完成",failed:"失败",cancelled:"已取消",running:"运行中",queued:"排队中",pending:"排队中"};
const roles=["source","first","reference","reference_2","reference_3","reference_4"];
const captions=["原片 · 720 × 1280","匹配首帧","参考图","参考图 2","参考图 3","参考图 4"];
const fixed=/^vfa1_[0-9a-f-]{36}$/;
let rows=[],filter="",large=false,selected=null,inputs={},ticket=null,key="",serial=0,scope=0,busy=false,timer,loading=0;
const covers=new Map(),urls=new Set();
function node(tag,text,cls){const n=document.createElement(tag);n.textContent=text??"";if(cls)n.className=cls;return n}
function notify(text){$("notice").textContent=text}
function guard(test){if(!test)throw new DOMException("已切换","AbortError")}
function problem(e){if(e.name!=="AbortError")notify(e.message||"请求失败，请重试")}
function run(fn){return (...args)=>Promise.resolve().then(()=>fn(...args)).catch(problem)}
function remember(blob){const u=URL.createObjectURL(blob);urls.add(u);return u}
function dispose(){for(const u of urls)URL.revokeObjectURL(u);urls.clear();covers.clear()}
function clearView(){
 for(const v of [src,dst])if(urls.has(v.src)&&!Object.values(inputs).some(item=>item.url===v.src)){URL.revokeObjectURL(v.src);urls.delete(v.src)}
 clearTimeout(timer);pause();for(const v of [src,dst]){v.removeAttribute("src");v.load()}
 $("download").hidden=true;$("download").removeAttribute("href");$("seek").value=0;$("time").textContent="00:00.00";
 $("frameNo").textContent=$("duration").textContent="";$("blocked").hidden=false;$("blocked").textContent="选择素材后开始超分";
 document.querySelector(".controls").hidden=$("modes").hidden=true;mode(0)
}
async function api(action,data){
 const s=scope, path="/api/v1/projects"+(action==="projects"?"":"/"+project.value+"/"+action);
 const res=await sdk.app.request({path,method:data?"POST":"GET",...(data?{body:data}:{})});
 guard(s===scope);
 if(res.status===403){reset();throw Error("授权已失效，请重新选择项目")}
 if(res.status!==200)throw Error(res.status===422?"请检查原片尺寸、帧数、首帧和参考图":"服务暂不可用，请重试");
 return res.data
}
function storageKey(){
 const ctx=sdk?.context?.get?.()||{};
 return ["refvsr",ctx.organizationId,ctx.userId,project.value].join(".")
}
function reset(){
 scope++;serial++;loading++;rows=[];inputs={};selected=ticket=null;key="";busy=false;
 clearView();dispose();gallery();fields();$("events").replaceChildren();$("workers").replaceChildren();
 $("kpis").replaceChildren();$("logs").textContent="";notify("")
}
function path(p,kind,id){
 const parts=p?.split("/")||[];
 if(parts.length!==6||parts[0]||parts[1]!=="studio"||parts[2]!=="dashboards"||parts[4]!==kind||
 !/^[a-f0-9-]{36}$/.test(parts[3])||!/^[a-f0-9-]{36}$/.test(parts[5])||(id&&parts[5]!==id))throw Error("素材会话失效");
 return p
}
async function hash(bytes){return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),b=>b.toString(16).padStart(2,"0")).join("")}
async function media(row,role,id,sha){
 const s=scope;
 const receipt=await sdk.capabilities.call("artifact.read",{mode:"download",project_id:project.value,
   video_task_id:row.task_id,video_role:"refvsr_"+role,artifact_id:id});
 guard(s===scope);
 if(receipt?.status!=="hit"||receipt.artifact_id!==id||!receipt.size||receipt.size>134217728||(sha&&sha!==receipt.sha256))throw Error("素材暂不可用");
 const res=await fetch(path(receipt.content_path,"content"),{credentials:"same-origin",redirect:"error",cache:"no-store"});
 if(!res.ok)throw Error("没有素材下载权限");
 const data=await res.arrayBuffer();
 if(data.byteLength!==receipt.size||await hash(data)!==receipt.sha256)throw Error("素材校验失败");
 guard(s===scope);return remember(new Blob([data],{type:receipt.mime}))
}
async function upload(file){
 const n=serial;
 if(file.type==="video/mp4"){const video=node("video"),url=URL.createObjectURL(file);try{await new Promise((ok,fail)=>{video.onloadedmetadata=ok;video.onerror=()=>fail(Error("无法读取原片"));video.src=url});if(video.videoWidth!==720||video.videoHeight!==1280)throw Error("原片必须为 720 × 1280")}finally{URL.revokeObjectURL(url)}}
 if(!file.size||file.size>134217728)throw Error("单个文件须在 128 MiB 以内");
 const sha256=await hash(await file.arrayBuffer()),now=Date.now().toString(16).padStart(12,"0");
 guard(n===serial);
 const id=now.slice(0,8)+"-"+now.slice(8)+"-7"+crypto.randomUUID().slice(15);
 const body={mode:"prepare_media",write_id:id,source:{kind:"user_import",project_id:project.value},mime:file.type,size:file.size,sha256};
 let r=await sdk.capabilities.call("artifact.write",body);guard(n===serial);
 if(r?.status==="prepared"){
  const res=await fetch(path(r.content_path,"uploads",id),{method:"PUT",credentials:"same-origin",redirect:"error",
    headers:{"Content-Type":"application/octet-stream","X-Artifact-Metadata":JSON.stringify(body)},body:file});
  if(!res.ok)throw Error("素材上传失败");r=await res.json()
 }
 guard(n===serial);
 if(r?.status!=="hit"||r.sha256!==sha256||!fixed.test(r.artifact_id)||r.size!==file.size)throw Error("素材尚未登记，请重试");
 return r.artifact_id
}
function title(row){return "参考超分 · "+row.task_id.slice(-8)}
function state(row){return states[row.status]||"进行中"}
function active(row){return row&&!["failed","cancelled","succeeded"].includes(row.status)}
function arrows(){const end=recent.scrollWidth-recent.clientWidth;$("prevWorks").disabled=recent.scrollLeft<1;$("nextWorks").disabled=recent.scrollLeft>=end-1}
function cover(row,el){
 if(!row.first_frame_artifact_id)return;
 const id=row.task_id;
 if(!covers.has(id))covers.set(id,media(row,"first",row.first_frame_artifact_id).catch(()=>null));
 covers.get(id).then(url=>{if(url&&el.isConnected){const img=node("img");img.src=url;img.alt="";el.prepend(img)}})
}
function gallery(){
 const q=$("query").value.toLowerCase(),origin=$("originFilter").value;
 const list=rows.filter(r=>(!origin||origin===r.origin)&&(!filter||filter===state(r))&&
   [r.task_id,title(r),r.prompt].join(" ").toLowerCase().includes(q));
 $("count").textContent=rows.length;$("recentCount").textContent=rows.length+" 项";$("summary").textContent="共 "+list.length+" 项";
 $("filters").replaceChildren();$("layout").textContent=large?"查看 · 网格画廊":"查看 · 大图";
 for(const label of ["","排队中","运行中","已完成","失败","已取消"]){
  const b=node("button",(label||"全部")+"  "+rows.filter(r=>!label||label===state(r)).length,filter===label?"on":"");
  b.onclick=()=>{filter=label;gallery()};$("filters").append(b)
 }
 const wall=$("wall");wall.className=large?"large":"";wall.replaceChildren();const x=recent.scrollLeft;recent.replaceChildren();
 if(!list.length)wall.append(node("div",rows.length?"没有符合条件的作品":"当前项目暂无作品","box empty"));
 for(const row of rows){
  const open=run(()=>choose(row)),b=node("button",null,"film");b.setAttribute("aria-current",String(row.task_id===selected?.task_id));
  const poster=node("span",null,"poster"),info=node("span",null,"info"),sub=node("small");
  sub.append(node("em",state(row),row.status==="failed"?"failed":"green"),node("span"," · "+row.origin));
  info.append(node("b",title(row)),sub);b.append(poster,info);b.onclick=open;recent.append(b);
  if(recent.children.length<=12)cover(row,poster);
  if(!list.includes(row))continue;
  const card=node("div",null,"work"),shot=node("div",null,"shot"),tags=node("div",null,"tags"),cap=node("div",null,"cap");
  tags.append(node("span",row.origin),node("b",state(row)));shot.append(tags);
  cap.append(node("b",title(row)),node("small",new Date(row.created_at).toLocaleString()));
  card.append(shot,cap);card.onclick=open;card.tabIndex=0;card.setAttribute("role","button");card.onkeydown=e=>{if(e.key==="Enter")open()};
  wall.append(card);if(wall.children.length<=24)cover(row,shot)
 }
 recent.scrollLeft=x;requestAnimationFrame(arrows)
}
function cleanFilters(){filter="";$("query").value=$("originFilter").value="";gallery()}
async function refresh(){
 if(!project.value)return;
 const id=++loading,r=await api("tasks");guard(id===loading);rows=r.items;gallery()
}
async function change(pid){
 project.value=$("scope").value=pid;reset();cleanFilters();sessionStorage.setItem("refvsr.project",pid);
 await refresh()
}
function go(page){
 if(project.value)sessionStorage.setItem(storageKey()+".view",page);
 pause();["works","editor","engine"].forEach((id,i)=>{$(id).hidden=id!==page;
 document.querySelectorAll(".page-tab")[i].classList.toggle("active",page===id)});
 if(page==="engine")run(monitor)();if(page==="editor")requestAnimationFrame(arrows);
 if(page==="works")run(refresh)()
}
function fields(){
 const pane=$("inputs");pane.replaceChildren();const live=active(selected);
 roles.forEach((role,i)=>{
  if(i>2&&!inputs[roles[i-1]]&&!inputs[role])return;
  const field=node("div",null,"field"),b=node("button",null,"material"),item=inputs[role];
  field.append(node("label",captions[i]),b);
  b.disabled=!!live||busy||!project.value;
  if(item?.url){const thumb=node(i?"img":"video");thumb.src=item.url;if(!i)thumb.muted=true;b.append(thumb)}
  b.append(node("span",item?.name||"＋ 选择"+captions[i]));b.title=item?.id||"";
  b.onclick=()=>{const file=node("input");file.type="file";file.accept=i?"image/png,image/jpeg,image/webp":"video/mp4";
   const n=serial;file.onchange=run(async()=>{const f=file.files[0];if(!f||n!==serial)return;
    busy=true;fields();$("hint").textContent="正在登记素材…";let error="";
    try{const id=await upload(f);guard(n===serial);inputs[role]={id,url:remember(f),name:f.name};busy=false;draft()}
    catch(e){error=e.message}finally{if(n===serial){busy=false;fields();if(error)$("hint").textContent=error}}
   });file.click()};
  pane.append(field)
 });
 $("submit").disabled=busy||!!live||!inputs.source||!inputs.first||!inputs.reference;
 $("submit").textContent=ticket?"确认开始超分":"开始超分";$("dismiss").hidden=!ticket;
 $("cancel").hidden=!live;$("cancel").disabled=busy;$("taskProgress").hidden=!live;
 $("hint").textContent=live?(selected.stage||state(selected)):ticket?"预检通过 · 1440 × 2560 · 保存到"+project.selectedOptions[0].textContent+" · "+Object.values(inputs).map(x=>x.id.slice(-6)).join(" / "):
 selected?.error||($("submit").disabled?"请选择原片、首帧和参考图":"单卡 2× · 提交前预检");
 $("resultTag").textContent=selected?state(selected):"待创建";
 document.querySelector("article h2").textContent=selected?title(selected):"作品预览"
}
function draft(){sessionStorage.removeItem(storageKey());serial++;selected=ticket=null;key="";clearView();fields();gallery()}
function create(){serial++;busy=false;inputs={};draft();go("editor")}
async function choose(row){
 const n=++serial;sessionStorage.setItem(storageKey(),row.task_id);busy=false;clearView();selected=row;key="";ticket=null;inputs={};notify("");
 const ids=[row.source_artifact_id,row.first_frame_artifact_id,...row.reference_artifact_ids];
 ids.forEach((id,i)=>{if(id)inputs[roles[i]]={id,name:captions[i]+" · "+id.slice(-6)}});
 go("editor");fields();gallery();$("blocked").textContent=row.error||row.stage||state(row);
 for(const [role,item] of Object.entries(inputs)){
  media(row,role,item.id).then(url=>{if(n===serial&&item===inputs[role]&&selected===row){item.url=url;fields();if(role==="source"){notify("");src.src=url;if(dst.src)mode(0);src.onloadedmetadata=()=>{if(n===serial)$("resultTag").textContent=state(row)+" · "+src.videoWidth+" × "+src.videoHeight+" · "+src.duration.toFixed(2)+" 秒"}}}}).catch(()=>{})
 }
 if(active(row)){timer=setTimeout(run(()=>poll(row,n)),4000);return}
 if(row.status!=="succeeded")return;
 $("blocked").textContent="读取成片…";
 try{
  const r=await api("result",{task_id:row.task_id});guard(n===serial);
  if(r.task_id!==row.task_id||!fixed.test(r.artifact_id))throw Error("成片回执不匹配");
  const url=await media(row,"output",r.artifact_id,r.sha256);guard(n===serial);
  dst.src=url;$("download").href=url;$("download").hidden=false;
  $("blocked").hidden=true;document.querySelector(".controls").hidden=false;$("modes").hidden=false;mode(src.src?0:2);
  if(!src.src)notify("原片暂不可用，可先取回成片")
 }catch(e){if(n===serial)$("blocked").textContent="成片读取失败，点击作品重试";throw e}
}
async function poll(row,n){
 guard(n===serial);
 try{const next=await api("status",{task_id:row.task_id});guard(n===serial);
 rows=rows.map(r=>r.task_id===next.task_id?next:r);
 if(!active(next))return choose(next);
 selected=next;fields();gallery();$("blocked").textContent=next.stage||state(next)
 }finally{if(n===serial&&active(selected))timer=setTimeout(run(()=>poll(row,n)),4500)}
}
async function submit(){
 if(busy||$("submit").disabled)return;const n=serial;busy=true;fields();
 const pending=storageKey()+".pending";
 const identity=await hash(new TextEncoder().encode(JSON.stringify([roles.map(role=>inputs[role]?.id),selected?.seed??42,selected?.prompt||""])));guard(n===serial);
 const prior=JSON.parse(sessionStorage.getItem(pending)||"null");
 key ||= prior?.identity===identity?prior.key:"refvsrui_"+crypto.randomUUID();
 const args={source_artifact_id:inputs.source.id,first_frame_artifact_id:inputs.first.id,
 reference_artifact_ids:roles.slice(2).filter(k=>inputs[k]).map(k=>inputs[k].id),idempotency_key:key,
 seed:selected?.seed??42,prompt:selected?.prompt||""};
 try{
  if(!ticket){
   const r=await api("preflight",args);guard(n===serial);
   if(!r?.confirmation?.signature)throw Error("预检回执不可用");
   ticket=r.confirmation
  }
  else{
   sessionStorage.setItem(pending,JSON.stringify({identity,key}));
   const row=await api("submit",{...args,confirmation:ticket});guard(n===serial);
   if(!row.task_id)throw Error("提交回执未确认，请刷新作品后重试");
   sessionStorage.removeItem(pending);
   rows=[row,...rows.filter(r=>r.task_id!==row.task_id)];await choose(row)}
 }catch(e){if(n===serial){ticket=null;notify(e.message)}throw e}finally{if(n===serial){busy=false;fields()}}
}
function pause(){src.pause();dst.pause();$("play").innerHTML=icon("play")}
function mode(i){
 if(i!==2&&!src.src)i=2;
 $("stage").className="stage "+["","wipe","solo"][i];$("slider").hidden=i!==1;
 [...$("modes").children].forEach((b,n)=>b.classList.toggle("selected",n===i))
}
function jump(n){pause();const time=Math.max(0,Math.min(n/24,dst.duration||0));dst.currentTime=time;if(src.src)src.currentTime=time}
async function play(){
 if(!dst.paused)return pause();if(!dst.src)return;
 if(dst.ended)jump(0);
 if(src.src)src.currentTime=dst.currentTime;
 try{await Promise.all([dst.play(),...(src.src?[src.play()]:[])]);$("play").innerHTML=icon("pause")}catch(e){pause();throw e}
}
dst.onloadedmetadata=()=>{$("seek").max=Math.max(0,Math.round(dst.duration*24)-1);$("duration").textContent="/ "+dst.duration.toFixed(2)+" 秒"};
dst.ontimeupdate=()=>{
 if(!dst.src)return;
 $("seek").value=Math.floor(dst.currentTime*24);$("time").textContent=dst.currentTime.toFixed(2)+" 秒";
 $("frameNo").textContent="第 "+(+$("seek").value+1)+" 帧";
 if(src.src&&Math.abs(src.currentTime-dst.currentTime)>.06)src.currentTime=dst.currentTime
};
dst.onended=pause;
async function monitor(){
 if(!project.value)return;
 const {version,items}=await api("engine");$("workers").replaceChildren();$("events").replaceChildren();$("kpis").replaceChildren();
 for(const [label,value,note] of [["工作负载",items.filter(w=>w.status.readyReplicas>0).length+" / 2","版本 "+version],
  ["GPU 租约",items.some(w=>w.leased)?"占用中":"未上报","Video MCP 管理"],["自动缩零","未启用","执行器常驻"]]){
  const box=node("div",null,"box");box.append(node("small",label),node("b",value),node("small",note));$("kpis").append(box)
 }
 for(const w of items){
  const s=w.status,tr=node("tr");
  for(const value of [w.name,s.readyReplicas>0?"运行中":s.desiredReplicas===0?"已停止":s.desiredReplicas>0?"启动中":"未上报",
    [s.cpu,s.memory,s.gpu].filter(Boolean).join(" · ")||"未上报",s.startedAt?Math.floor((Date.now()-Date.parse(s.startedAt))/60000)+" 分钟":"未上报","由 Station 管理"])tr.append(node("td",value));
  $("workers").append(tr);
  for(const e of w.events)$("events").append(node("div",[e.timestamp,w.name,e.reason].join(" "),"row"))
 }
 if(!$("events").children.length)$("events").textContent="暂无事件";
 $("logs").textContent=items[$("container").selectedIndex?0:1].logs||"暂无日志"
}
const actions=[()=>go("works"),()=>go("editor"),()=>go("engine"),()=>change($("scope").value),gallery,gallery,
 ()=>{large=!large;gallery()},cleanFilters,refresh,create,monitor,monitor,create,()=>change(project.value),submit,
 ()=>mode(0),()=>mode(1),()=>mode(2),()=>$("stage").style.setProperty("--cut",$("split").value+"%"),
 ()=>jump(+$("seek").value),()=>jump(+$("seek").value-1),play,()=>jump(+$("seek").value+1),
 e=>src.playbackRate=dst.playbackRate=+e.target.value,e=>{dst.muted=!dst.muted;e.target.closest("button").innerHTML=icon(dst.muted?"mute":"sound")},
 ()=>document.fullscreenElement?document.exitFullscreen():document.querySelector("article").requestFullscreen(),
 ()=>recent.scrollBy({left:-recent.clientWidth*.8,behavior:"smooth"}),()=>recent.scrollBy({left:recent.clientWidth*.8,behavior:"smooth"}),
 ()=>go("works"),()=>{cleanFilters();go("works")},arrows];
for(const type of ["click","input","change","scroll"])for(const el of document.querySelectorAll("[data-"+type+"]"))el.addEventListener(type,run(actions[el.dataset[type]]));
$("dismiss").onclick=()=>{ticket=null;fields()};
$("cancel").onclick=run(async()=>{
 if(!active(selected)||busy)return;
 const n=serial;busy=true;fields();
 try{const r=await api("cancel",{task_id:selected.task_id});guard(n===serial);rows=rows.map(x=>x.task_id===r.task_id?r:x);await choose(r)}
 finally{if(n===serial){busy=false;fields()}}
});
async function init(){
 reset();project.replaceChildren();$("scope").replaceChildren();
 if(!sdk?.app?.request)throw Error("请从 Studio 中打开此应用");
 const {items}=await api("projects");
 for(const p of items)for(const el of [project,$("scope")])el.add(new Option(p.name,p.project_id));
 if(!items.length){notify("暂无可访问项目");return}
 const saved=sessionStorage.getItem("refvsr.project");
 await change(items.find(p=>p.project_id===saved)?.project_id||items[0].project_id);
 const selectedId=sessionStorage.getItem(storageKey());
 const restored=rows.find(r=>r.task_id===selectedId);
 if(restored&&sessionStorage.getItem(storageKey()+".view")==="editor")await choose(restored)
}
sdk?.context?.subscribe?.(run(init));
window.addEventListener("pagehide",reset);
window.addEventListener("resize",arrows);
run(init)()
})();
