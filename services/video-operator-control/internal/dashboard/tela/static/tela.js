const $ = (id) => document.getElementById(id);
const host = window.$wujie?.props;
const sdk = host?.appSDK || host?.sdk || window.AppSDK || window.__VF_APP_SDK__;
document.querySelector(".operator-app").classList.toggle("studio-embedded", !!sdk?.app?.request);
let boundProjectId = "",
  selectedProject = "",
  availableProjects = [],
  returnHash = "";
try {
  selectedProject = sessionStorage.getItem("tela.projectId") || "";
} catch {}
function taskIdFromHash() {
  const path = sdk?.navigation?.get?.()?.path ?? location.hash;
  return /^(?:#?\/?)(?:apps\/tela\/)?tasks\/([\w-]+)(?:[?#].*)?$/.exec(path)?.[1] || "";
}
function withProject(path, skipProject = false) {
  if (skipProject || boundProjectId || !selectedProject) return path;
  if (!/^(?:tasks|materials)(?:\/|$)/.test(path)) return path;
  if (sdk?.app?.request) return "projects/" + encodeURIComponent(selectedProject) + "/" + path;
  if (/(?:^|[?&])project_id=/.test(path)) return path;
  return path + (path.includes("?") ? "&" : "?") + "project_id=" + encodeURIComponent(selectedProject);
}
async function api(path, body, method = body ? "POST" : "GET", skipProject = false) {
  const reqPath = withProject(path, skipProject);
  if (sdk?.app?.request) {
    const r = await sdk.app.request({
      path: "/api/v1/" + reqPath,
      method,
      ...(body ? { body } : {}),
    });
    if (r.status >= 200 && r.status < 300) return r.data;
    throw Error(r.data?.message || "请求失败");
  }
  const r = await fetch("api/v1/" + reqPath, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) throw Error(data.message || data.errorCode || "请求失败");
  return data;
}
function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function btn(text, fn, cls = "soft") {
  let b = el("button", text, cls);
  b.onclick = fn;
  return b;
}
function warn(e, source = "") {
  $("notice").dataset.source = source;
  $("notice").hidden = !e;
  $("notice").textContent = e?.message || e || "";
}
function modal(title, ...children) {
  $("head").textContent = title;
  $("inside").replaceChildren(...children);
  $("modal").showModal();
}
const slotList = {
  T2VA: [],
  I2VA: ["first"],
  FL2VA: ["first", "last"],
  REF2VA: ["reference","source","audio"],
  Extend: ["source"],
  Dub: ["source"],
  Inpaint: ["source", "mask"],
  FaceFix: ["source", "mask", "reference"],
};
const labels = {
  source: "视频",audio:"参考音频",
  reference: "参考图",
  mask: "遮罩 PNG / MP4",
  first: "首帧",
  last: "尾帧",
};
let profile = {},
  tasks = [],
  task,
  args = {},
  page = "works",
  filter = "succeeded",
  busy = false,
  lastKey = "",
  lastBody = "",
  serial = 0;
const statuses = {
  queued: "排队中",
  running: "进行中",
  warming: "启动中",
  succeeded: "已完成",
  failed: "失败",
  cancelled: "已取消",
  archiving: "归档中",
  unavailable: "缺少固定版本",
};
const fixedID = /^vfa1_[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const handleID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const mediaTypes = ["image/jpeg","image/png","image/webp","audio/wav","video/mp4"];
function mediaScope() {
  const ctx = sdk?.context?.get();
  if (!selectedProject || !ctx?.userId || !ctx.organizationId || !ctx.stationId || !sdk?.capabilities?.call ||
      (ctx.projectId && ctx.projectId !== selectedProject)) throw Error("请在 Studio 中打开已授权的项目");
  return JSON.stringify([ctx.stationId,ctx.organizationId,ctx.userId,selectedProject,ctx.appId,ctx.installationId,ctx.contextRevision]);
}
function checkScope(scope) {
  if (mediaScope() !== scope) throw Error("项目或登录身份已变化，请重新选择素材");
}
function sessionPath(path, kind, key) {
  const parts = typeof path === "string" ? path.split("/") : [];
  if (parts.length !== 6 || parts[0] || parts[1] !== "studio" || parts[2] !== "dashboards" ||
      !handleID.test(parts[3]) || parts[4] !== kind || (key ? parts[5] !== key : !handleID.test(parts[5])))
    throw Error("素材会话地址无效");
  return path;
}
async function sha256Of(bytes) {
  const hash = await crypto.subtle.digest("SHA-256",bytes);
  return Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,"0")).join("");
}
async function boundedBytes(response, max) {
  if (!response.ok || response.redirected || !response.body) throw Error("素材传输中断，请重试");
  const reader=response.body.getReader(), bytes=new Uint8Array(max);
  let offset=0;
  try {
    for (;;) {
      const {done,value}=await reader.read();
      if (done) return bytes.subarray(0,offset);
      if (offset+value.length>max) { await reader.cancel(); throw Error("素材长度不一致"); }
      bytes.set(value,offset);
      offset+=value.length;
    }
  } finally { reader.releaseLock(); }
}
const loading = new Map();
const outputInfo = new WeakMap();
const outputNodes = new Map();
// Studio allows 16 in-flight calls per dashboard. Share eight slots across
// gallery previews, recent videos and task inputs, leaving room for user actions.
const mediaQueue = [];
let activeMedia = 0;
let projectRequests = new AbortController();
async function readMovie(taskId, role = "output", fixed) {
  const {signal} = projectRequests;
  const scope=mediaScope();
  const row=[task,viewed,...tasks].find(t=>t?.taskId===taskId && t.projectId===selectedProject);
  const id=fixed || (role==="output" ? row?.outputArtifactId : row?.fixedInputs?.[role]);
  if (!fixedID.test(id)) throw Error("缺少固定素材版本");
  if (activeMedia < 8) activeMedia++;
  else await new Promise(resolve => mediaQueue.push(resolve));
  try {
    checkScope(scope);
    signal.throwIfAborted();
    const blob = await readArtifact(taskId, role, id, scope, signal);
    signal.throwIfAborted();
    return blob;
  } finally {
    const next = mediaQueue.shift();
    if (next) next();
    else activeMedia--;
  }
}
async function readArtifact(taskId, role, id, scope, signal) {
  const receipt=await sdk.capabilities.call("artifact.read",{
    mode:"download",project_id:selectedProject,tela_task_id:taskId,role,artifact_id:id
  });
  checkScope(scope);
  const type=receipt?.mime;
  if (receipt?.status!=="hit" || receipt.artifact_id!==id || !mediaTypes.includes(type) || (role==="output" && type!=="video/mp4") ||
      !Number.isSafeInteger(receipt.size) || receipt.size<=0 || receipt.size>128*1024*1024 ||
      !/^[a-f0-9]{64}$/.test(receipt.sha256)) throw Error("素材回执无效或超出预览范围");
  const response=await fetch(sessionPath(receipt.content_path,"content"),{
    credentials:"same-origin",redirect:"error",cache:"no-store",signal
  });
  if (response.headers.get("Content-Type")?.split(";")[0]!==type) throw Error("素材类型不一致");
  const bytes=await boundedBytes(response,receipt.size);
  if (bytes.length!==receipt.size || await sha256Of(bytes)!==receipt.sha256) throw Error("素材校验失败");
  checkScope(scope);
  const blob = new Blob([bytes], { type });
  if (role === "output") outputInfo.set(blob, {scope, taskId, id, size:bytes.length, sha256:receipt.sha256});
  if (role === "source" && type === "video/mp4") {
    // ISO BMFF hdlr: type, version/flags, pre_defined, handler_type.
    for (let i = bytes.indexOf(104); i >= 0 && i + 16 <= bytes.length; i = bytes.indexOf(104,i+1)) {
      if (bytes[i+1] === 100 && bytes[i+2] === 108 && bytes[i+3] === 114 &&
          bytes[i+12] === 115 && bytes[i+13] === 111 && bytes[i+14] === 117 && bytes[i+15] === 110) {
        blob.hasAudio = true;
        break;
      }
    }
  }
  return blob;
}
const urls = new Map();
let outputEpoch = 0;
async function confirmOutput(info) {
  checkScope(info.scope);
  const r = await sdk.capabilities.call("artifact.read", {
    mode:"metadata", project_id:selectedProject, tela_task_id:info.taskId, role:"output", artifact_id:info.id
  });
  checkScope(info.scope);
  if (r?.status!=="hit" || r.artifact_id!==info.id || r.mime!=="video/mp4" ||
      r.size!==info.size || r.sha256!==info.sha256) throw Error("成片版本已变化");
}
function discardOutput(blob) {
  outputInfo.delete(blob);
  for (const [node, entry] of outputNodes) {
    if (entry.blob === blob) releaseOutput(node);
  }
}
async function previewOutput(scope, taskId, id) {
  for (const [node, info] of outputNodes) {
    if (!node.isConnected || info.scope !== scope || info.taskId !== taskId || info.id !== id) continue;
    try {
      await confirmOutput(info);
    } catch (err) {
      discardOutput(info.blob);
      throw err;
    }
    // Changing views detaches the old node while the metadata request is in flight.
    if (!outputInfo.has(info.blob)) throw Error("成片预览已失效");
    return info.blob;
  }
  return readMovie(taskId, "output", id);
}
async function readOutput(taskId, id) {
  const epoch = outputEpoch;
  const scope = mediaScope();
  const key = JSON.stringify([epoch, scope, taskId, id]);
  if (!loading.has(key))
    loading.set(key, previewOutput(scope, taskId, id).finally(() => loading.delete(key)));
  const blob = await loading.get(key);
  if (epoch !== outputEpoch) throw Error("成片预览已失效");
  return blob;
}
function releaseOutput(node) {
  const info = outputNodes.get(node);
  if (!info) return;
  outputNodes.delete(node);
  URL.revokeObjectURL(urls.get(node));
  urls.delete(node);
  node.removeAttribute("src");
  node.load();
  if (info.link && info.link.onclick === info.save) {
    info.link.onclick = null;
    info.link.hidden = true;
    info.link.removeAttribute("href");
  }
}
function clearOutputs() {
  outputEpoch++;
  for (const node of outputNodes.keys()) releaseOutput(node);
}
function invalidateProject() {
  ++routeEpoch;
  boundProjectId = "";
  availableProjects = [];
  selectProject("");
  go("works", false);
  warn("项目或登录身份已变化，请重新打开项目。");
}
if (sdk?.lifecycle?.subscribe) {
  const off = sdk.lifecycle.subscribe(event => {
    if (event === "dispose") invalidateProject();
  });
  window.addEventListener("pagehide", () => off?.(), {once:true});
}
if (sdk?.context?.subscribe) {
  function contextKey() {
    try {
      const c = sdk.context.get();
      return JSON.stringify([c.stationId,c.organizationId,c.userId,c.projectId,c.appId,c.installationId,c.contextRevision]);
    } catch { return null; }
  }
  let previous = contextKey();
  const off = sdk.context.subscribe(() => {
    const key = contextKey();
    if (key === previous) return;
    previous = key;
    invalidateProject();
  });
  window.addEventListener("pagehide", () => { if (typeof off === "function") off(); }, {once:true});
}
function trackOutput(node, blob, link) {
  const info = outputInfo.get(blob);
  const src = urls.get(node);
  const current = { ...info, link, blob };
  outputNodes.set(node, current);
  if (!link) return;
  node.setAttribute("controlslist", "nodownload");
  link.removeAttribute("download");
  link.href = "#";
  link.hidden = false;
  let pending = false;
  link.onclick = current.save = async event => {
    event.preventDefault();
    if (pending || !node.isConnected || urls.get(node)!==src) return;
    pending = true;
    try {
      await confirmOutput(info);
      if (!node.isConnected || !link.isConnected || link.onclick!==current.save ||
          urls.get(node)!==src || node.src!==src || node.closest("[hidden]")) return;
      const download = document.createElement("a");
      download.href = src;
      download.download = "Tela-" + info.taskId + ".mp4";
      download.click();
    } catch {
      if (outputNodes.get(node)!==current) return;
      discardOutput(blob);
      warn("成片授权或版本未确认，请重新打开任务。");
    } finally {
      pending = false;
    }
  };
}
function releaseMovies() {
  for (const [node, src] of urls) {
    if (!node.isConnected) {
      if (outputNodes.has(node)) {
        releaseOutput(node);
        continue;
      }
      URL.revokeObjectURL(src);
      urls.delete(node);
    }
  }
}
new MutationObserver(releaseMovies).observe(document.body, {childList: true, subtree: true});
window.addEventListener("pagehide", () => {
  projectRequests.abort();
  resetReferences();
  clearOutputs();
  for (const src of urls.values()) URL.revokeObjectURL(src);
  urls.clear();
});
async function showMovie(v, taskId, id) {
  try {
    const blob = await readOutput(taskId, id);
    if (!v.isConnected) return;
    checkScope(outputInfo.get(blob).scope);
    const src = URL.createObjectURL(blob);
    urls.set(v, src);
    v.src = src;
    trackOutput(v, blob, v.controls ? $("download") : null);
  } catch (e) {
    if (v.isConnected && !v.controls) v.onerror?.();
    if (v.isConnected && v.controls) {
      $("screen").textContent = e.message || "视频读取失败";
      $("download").hidden = true;
    }
  }
}
function video(id, controls = false, taskId = "") {
  const v = el("video");
  v.playsInline = true;
  v.controls = controls;
  v.preload = "metadata";
  v.muted = !controls;
  if (controls || !window.IntersectionObserver) showMovie(v, taskId, id);
  else {
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      showMovie(v, taskId, id);
    });
    observer.observe(v);
  }
  if (controls)
    v.style.cssText = "width:100%;height:100%;min-height:0;object-fit:contain";
  return v;
}
$("closeModal").onclick = () => $("modal").close();
$("allWorks").onclick = () => go("works");
$("example").onclick = () => {
  const c = profile.capabilities;
  const info = el(
    "p",
    "Sfumato AI · CC BY 4.0 · " +
      (c?.dataset || "") +
      " · 近似复现，源视频 73 帧，保留音轨，种子 1489，INT8，单次提交一条任务。",
  );
  const problem =
    c?.exampleProblem || (!c?.inventory?.crushPrompt ? "官方提示词不可用" : "");
  if (!problem && profile.projectRequired) return modal("Crush · REF2VA", info, el("p", "当前未关联项目，无法读取素材。"));
  if (problem) return modal("Crush · REF2VA", info, el("p", problem));
  const form = el("form");
  for (const [name, title] of [
    ["source", "guide-crush-3s.mp4"],
    ["reference", "dama_sheet_final.png"],
  ]) {
    const label = el("label", title),
      input = el("input");
    Object.assign(input, { name, required: true, placeholder: "项目素材 ID" });
    label.append(input);
    form.append(label);
  }
  const note = el("small", "正在核对项目中的案例素材…");
  form.append(note, el("button", "载入案例", "btn primary"));
  api("materials")
    .then(({ items }) => {
      const missing = [];
      for (const name of ["source", "reference"]) {
        const sha = c.crushInputs?.[name];
        const found = sha && items.find((x) => x.sha256 === sha);
        if (!found) missing.push(labels[name]);
        else if (!form.elements[name].value)
          form.elements[name].value = found.id;
      }
      note.textContent = missing.length
        ? "未匹配到" + missing.join("、") + "，可填写项目素材 ID"
        : "两项素材摘要匹配，提交时将复核文件";
    })
    .catch((e) => {
      note.textContent = e.message;
    });
  form.onsubmit = (e) => {
    e.preventDefault();
    load(null);
    args = {
      ...args,
      ...Object.fromEntries(new FormData(form)),
      example: "crush",
    };
    refs.reference=[args.reference];refs.source=[args.source];
    $("modes").selectedIndex = 3;
    $("desc").value = c.inventory.crushPrompt;
    $("length").value = "0";
    $("size").selectedIndex = 3;
    material();
    $("modal").close();
  };
  modal("Crush · REF2VA", info, form);
};
function mode() {
  return $("modes").selectedOptions[0].text.split(" ")[0];
}
function check() {
  const m = mode(),
    c = profile.capabilities,
    problem = profile.projectRequired ? "当前未关联项目，暂时无法生成视频。" : profile.stopped
      ? "应用已停止"
      : !c?.available
        ? "环境清单不可用"
        : c.blocked?.[m] || (!c.revision ? "模型摘要不可用" : "");
  const fixed = ["Inpaint", "FaceFix", "Dub"].includes(m),
    follow = fixed || (m === "REF2VA" && refs.source.length);
  for (const id of ["size", "length"]) {
    const n = $(id);
    n.disabled = fixed;
    n.options[3].disabled = !follow;
    if (fixed) n.selectedIndex = 3;
    else if (!follow && n.selectedIndex === 3) n.selectedIndex = 0;
  }
  $("durLabel").textContent = m === "Extend" ? "新增时长" : "时长";
  $("submit").disabled = !!problem || busy;
  const sec = $("length").value === "-1" ? args.seconds : +$("length").value;
  const frames = 5 + 17 * Math.ceil((Math.ceil(sec * 24) - 5) / 17);
  $("summarySpec").textContent =
    problem ||
    (!sec
      ? "沿用源视频时长"
      : sec +
        " 秒 · 24 fps 预估 " +
        frames +
        " 帧 / " +
        (frames / 24).toFixed(2) +
        " 秒");
  const pixels=$("size").selectedIndex===8?args.width+"×"+args.height:$("size").value
  if(!problem)$("summarySpec").textContent=pixels+" · "+$("summarySpec").textContent
  syncQuick(problem?null:{pixels})
  $("runInfo").textContent =
    "Tela " +
    (c?.inventory?.version || "—") +
    " · 种子 " +
    args.seed +
    (args.example ? " · Crush 近似复现" : "");
}
async function pickMaterial(k) {
  const search = el("input"),
    grid = el("div", null, "material-grid"),
    feedback = el("p", "加载项目素材…");
  search.type = "search";
  search.placeholder = "搜索文件名或素材 ID";
  const choose = (id) => {
    args[k] = id;
    $("modal").close();
    material();
  };
  modal(
    labels[k],
    search,
    feedback,
    grid,
    ...(args[k] ? [btn("移除素材", () => choose(""))] : []),
  );
  try {
    if (profile.projectRequired) throw Error("当前未关联项目，无法读取素材。");
    const { items } = await api("materials");
    if (!grid.isConnected) return;
    const list = items.filter(x=> k==="source" ? x.kind==="tela-video"
      : k==="mask" ? ["tela-mask","tela-video","image"].includes(x.kind) : x.kind==="image");
    function show() {
      const q = search.value.trim().toLowerCase();
      const matched = list.filter((x) =>
        (x.name + " " + x.id).toLowerCase().includes(q),
      );
      feedback.textContent = matched.length
        ? "匹配 " + matched.length + " 项，显示前 24 项"
        : "没有匹配的项目素材";
      grid.replaceChildren(
        ...matched.slice(0, 24).map((x) => {
          const card = btn("", () => choose(x.id), "material-card");
          const thumb = el("span","加载中…");
          readMovie(x.taskId,x.role,x.id).then(blob=>{
            if(!card.isConnected) return;
            if (k==="mask" && !["video/mp4","image/png"].includes(blob.type)) {
              card.remove(); return;
            }
            const node=el(blob.type==="video/mp4"?"video":"img");
            const src=URL.createObjectURL(blob);
            urls.set(node,src);
            node.src=src;
            thumb.replaceWith(node);
          }).catch(()=>{thumb.textContent="预览不可用";card.disabled=true});
          card.title = x.id;
          card.append(thumb, el("span", x.name), el("small", x.id.slice(-8)));
          return card;
        }),
      );
    }
    search.oninput = show;
    show();
  } catch (e) {
    feedback.textContent = e.message;
  }
}
const types={reference:['图像','image','img',8],source:['视频','video','video',16],audio:['音频','audio','audio',16]}
const refs={reference:[],source:[],audio:[]}
const assets=k=>refs[k]
let sourceInfo=null
const toast=warn
const promptBox=$('desc')
const token=/@(图像|视频|音频)(\d+)/g
function action(parent,label,fn){
 const b=document.createElement('button')
 b.textContent=label;b.onclick=fn;parent.append(b);return b
}
function updateAssets(k,list,order){
 if(order)promptBox.value=promptBox.value.replace(token,(text,type,n)=>{
  if(type!==types[k][0])return text
  const index=order.indexOf(Number(n)-1)
  return index<0?'@失效'+type+n:'@'+type+(index+1)
 })
 for(const old of refs[k])if(!list.includes(old)&&fileRefs.has(old)){URL.revokeObjectURL(old);fileRefs.delete(old)}
 refs[k]=list
 if(k==='source')sourceInfo=null
 material()
}
function chooseFiles(k,index){
 const input=document.createElement('input')
 input.type='file';input.accept={reference:'image/png,image/jpeg,image/webp',source:'video/mp4',audio:'audio/*'}[k];input.multiple=index==null
 input.onchange=()=>addFiles(k,input.files,index)
 input.click()
}
function addFiles(k,files,index){
 const list=[...assets(k)],[label,mime]=types[k],max=profile.capabilities?.referenceLimits?.[k]||types[k][3]
 if(!files.length)return
 warn('')
 if([...files].some(f=>!f.size||f.size>128*1024*1024))return warn('每个文件须非空且不超过 128 MiB')
 if([...files].some(f=>k!=='audio'&&!['video/mp4','image/png','image/jpeg','image/webp'].includes(f.type)))return warn('请使用 MP4、PNG、JPEG 或 WebP')
 if([...files].some(f=>!f.type.startsWith(mime+'/')))return toast('请添加'+label+'文件')
 if(index==null&&list.length+files.length>max)return toast('最多添加 '+max+' 个'+label)
 list.splice(index??list.length,index==null?0:1,...Array.from(files,f=>{const src=URL.createObjectURL(f);fileRefs.set(src,{file:f});return src}))
 updateAssets(k,list)
}
function previewAsset(k,i){
 const list=[...assets(k)],order=list.map((_,j)=>j)
 modal('参考'+types[k][0]+' '+(i+1),el('div',null,'actions'))
 const bar=$('inside').firstChild,media=document.createElement(types[k][2])
 media.className='assetPreview';media.controls=true;if(clip(list[i]))media.src=clip(list[i])
 media.onerror=()=>media.replaceWith('无法预览，请替换素材')
 bar.before(media)
 $('modal').addEventListener('close',()=>media.pause?.(),{once:true})
 function move(to){
  order.splice(to,0,...order.splice(i,1))
  $('modal').close();updateAssets(k,order.map(j=>list[j]),order)
 }
 action(bar,'前移',()=>move(i-1)).disabled=!i
 action(bar,'后移',()=>move(i+1)).disabled=i===list.length-1
 action(bar,'替换',()=>{$('modal').close();chooseFiles(k,i)})
 action(bar,'移除',()=>{order.splice(i,1);list.splice(i,1);$('modal').close();updateAssets(k,list,order)})
 for(const b of bar.children)b.className='btn'
}
async function waveform(url,canvas){
 try{
  const data=await (await fetch(url)).arrayBuffer()
  const buffer=await new OfflineAudioContext(1,1,16000).decodeAudioData(data)
  const channel=buffer.getChannelData(0),ctx=canvas.getContext('2d')
  ctx.fillStyle='#159875'
  for(let i=0;i<60;i++){
   let peak=0
   for(let j=Math.floor(channel.length*i/60);j<channel.length*(i+1)/60;j++)peak=Math.max(peak,Math.abs(channel[j]))
   const h=Math.max(4,peak*145);ctx.fillRect(i*5,75-h/2,3,h)
  }
 }catch{canvas.replaceWith('试听')}
}
function referenceRow(k){
 const [label]=types[k],max=profile.capabilities?.referenceLimits?.[k]||types[k][3],list=assets(k),group=document.createElement('div')
 group.className='assetRow'
 group.innerHTML='<div class="row"><b>参考'+label+'</b><small>'+list.length+' / '+max+'</small></div><div class="tray"></div>'
 const tray=group.lastChild
 group.ondragover=e=>{e.preventDefault();group.classList.add('drag')}
 group.ondragleave=()=>group.classList.remove('drag')
 group.ondrop=e=>{e.preventDefault();group.classList.remove('drag');addFiles(k,e.dataTransfer.files)}
 list.forEach((v,i)=>{
  const b=action(tray,'',()=>previewAsset(k,i)),caption=document.createElement('span')
  const media=document.createElement(types[k][2]),url=clip(v)
  if(k==='source')b.className='videoRef'
  b.title='预览与管理'+label+(i+1);caption.textContent=label+(i+1)
  if(k==='audio'){
   b.className='sound';const canvas=document.createElement('canvas');b.append(canvas);if(url)waveform(url,canvas)
  }else b.append(media)
  media.muted=true;media.preload='metadata'
  media.onloadedmetadata=()=>{if(k==='source'&&i===0&&media.isConnected)sourceInfo={pixels:media.videoWidth+'×'+media.videoHeight};caption.textContent='▶ '+label+(i+1)+' · '+Math.round(media.duration)+'s'}
  media.onerror=()=>caption.textContent='请替换'
  if(url)media.src=k==='source'?url+'#t=0.1':url;b.append(caption)
 })
 if(list.length<max){
  const add=action(tray,'＋',()=>chooseFiles(k))
  add.className='add';add.title='添加参考'+label;add.setAttribute('aria-label',add.title)
 }
 $('slots').append(group)
}
function mentions(typed){
 const menu=$('mentionList'),end=promptBox.selectionEnd,start=promptBox.selectionStart-(typed?1:0)
 menu.replaceChildren()
 for(const k of Object.keys(types))assets(k).forEach((v,i)=>{
  const name='@'+types[k][0]+(i+1)
  action(menu,name,()=>{promptBox.setRangeText(name+' ',start,end,'end');menu.hidden=true;promptBox.focus()})
 })
 if(!menu.childElementCount)menu.textContent='请先添加参考素材'
 menu.hidden=false
}
$('mention').onclick=()=>mentions(false)
promptBox.oninput=e=>{if(mode()==='REF2VA'&&e.data==='@')mentions(true);else $('mentionList').hidden=true}
$('expand').onclick=()=>{
 const expanded=$('writing').classList.toggle('full')
 $('expand').textContent=expanded?'退出全屏':'⛶ 全屏编辑'
 $('spec').inert=expanded;promptBox.focus()
}
document.addEventListener('keydown',e=>{
 if(e.key!=='Escape'||$('modal').open)return
 if(!$('mentionList').hidden)$('mentionList').hidden=true
 else if($('writing').classList.contains('full'))$('expand').click()
 $('choices').hidden=true
})
document.addEventListener('pointerdown',e=>{
 if(!e.target.closest('#mentions'))$('mentionList').hidden=true
 if(!e.target.closest('.quick,#choices'))$('choices').hidden=true
})
const ratios=['自动','21:9','16:9','4:3','1:1','3:4','9:16']
function syncQuick(spec){
 const customSeconds=args.seconds
 const follow=$('size').selectedIndex===3
 const dims=spec?.pixels.split('×').map(Number)
 const ratio=follow?'原片':args.ratio||'自动'
 const quality=follow?'原片':args.quality?args.quality+'p':dims?Math.min(...dims)+'p':'自定义'
 const time=$('length').selectedIndex===3?'原片':($('length').value==='-1'?customSeconds:$('length').value)+'s'
 for(const [id,value] of [['timeBtn',time],['ratioBtn',ratio],['qualityBtn',quality]]){
  $(id).firstElementChild.nextElementSibling.textContent=value
  $(id).title=$('summarySpec').textContent;$(id).disabled=$('size').disabled
 }
 $('specError').hidden=!!spec;$('specError').textContent=$('summarySpec').textContent
}
function applyPixels(){
 const parts=(args.ratio||'自动').split(':').map(Number)
 const [w,h]=sourceInfo?sourceInfo.pixels.split('×').map(Number):[16,9]
 const aspect=parts[0]?parts[0]/parts[1]:w/h
 const short=args.quality||704,wide=Math.max(aspect,1/aspect)
 const long=wide===16/9?({704:1280,768:1344,1088:1920}[short]||864):Math.round(short*wide/32)*32
 ;[args.width,args.height]=aspect>=1?[long,short]:[short,long]
 $('size').selectedIndex=8;check()
}
function openChoices(mode){
 const box=$('choices'),time=mode==='时长',el=$(time?'length':'size')
 if(!box.hidden&&box.dataset.mode===mode){box.hidden=true;return}
 box.dataset.mode=mode;box.hidden=false
 box.innerHTML='<div class="row"><b>'+mode+'</b><small></small></div><div class="items"></div><p class="mut"></p>'
 const items=box.children[1],note=box.lastChild
 function option(label,on,fn){
  const b=action(items,label,()=>{box.hidden=true;fn()})
  b.classList.toggle('chosen',on);return b
 }
 if(time){
  const steps=[3,5,10,15],range=document.createElement('input')
  range.type='range';range.min=0;range.max=3;range.value=Math.max(0,steps.indexOf(+el.value))
  range.setAttribute('aria-label','目标时长')
  items.append(range)
  const ticks=document.createElement('div');ticks.className='row ticks';items.append(ticks)
  range.oninput=()=>{el.value=steps[range.value];check();note.textContent=$('summarySpec').textContent;box.querySelector('small').textContent=el.value+' 秒'}
  steps.forEach((s,i)=>action(ticks,s+'s',()=>{range.value=i;range.oninput()}))
 }else if(mode==='画面比例'){
  items.className='options'
  for(const r of ratios){
   const b=option(r,($('size').selectedIndex!==3&&(args.ratio||'自动')===r),()=>{args.ratio=r;applyPixels()})
   const [w,h]=r==='自动'?[1,1]:r.split(':').map(Number),icon=document.createElement('i')
   icon.style.width=18*w/Math.max(w,h)+'px';icon.style.height=18*h/Math.max(w,h)+'px'
   if(r==='自动')icon.style.borderStyle='dashed'
   b.prepend(icon)
  }
 }else{
  for(const q of [480,704,768,1088])option(q+'p',$('qualityBtn').textContent===q+'p',()=>{if(args.ratio==='自定义')args.ratio='自动';args.quality=q;applyPixels()})
 }
 if(!el.options[3].disabled)option('跟随原片',el.selectedIndex===3,()=>{el.selectedIndex=3;check()})
 option(time?'自定义时长…':'自定义分辨率…',false,()=>{el.selectedIndex=time?5:8;custom(time?'length':'size')})
 note.textContent=$('summarySpec').textContent
}
$('timeBtn').onclick=()=>openChoices('时长')
$('ratioBtn').onclick=()=>openChoices('画面比例')
$('qualityBtn').onclick=()=>openChoices('画质')
const fileRefs=new Map()
const refKey=(key,n)=>n===1?key:key+'_'+n
function roleList(data){
 const list=[]
 for(const [k,type] of Object.entries(types)){
  for(let n=1;n<=type[3];n++){
   const key=refKey(k,n)
   if(data[key])list.push(key)
  }
 }
 return list
}
function resetReferences(t){
 for(const src of fileRefs.keys())URL.revokeObjectURL(src)
 fileRefs.clear()
 sourceInfo=null
 for(const k of Object.keys(types))refs[k]=[]
 if(t?.params?.mode!=='REF2VA')return
 for(const role of roleList(t.params)){
  const key=role.split('_')[0],id=t.params[role]
  refs[key].push(id)
  const group=refs[key]
  readMovie(t.taskId,role).then(blob=>{
   if(group!==refs[key]||!group.includes(id))return
   const src=URL.createObjectURL(blob)
   fileRefs.set(src,{id})
   group[group.indexOf(id)]=src
   if(mode()==='REF2VA')material()
  }).catch(()=>warn('部分参考素材无法预览，请替换后再生成'))
 }
}
function clip(v){return fileRefs.has(v)?v:null}
async function wavFile(file){
 if(['audio/wav','audio/x-wav','audio/wave'].includes(file.type))return file
 const audio=await new OfflineAudioContext(1,1,44100).decodeAudioData(await file.arrayBuffer())
 const channels=Math.min(2,audio.numberOfChannels),size=audio.length*channels*2
 if(size+44>128*1024*1024)throw Error('转换后音频超过 128 MiB')
 const out=new Uint8Array(size+44),v=new DataView(out.buffer)
 for(const [offset,s] of [[0,'RIFF'],[8,'WAVEfmt '],[36,'data']])out.set(new TextEncoder().encode(s),offset)
 for(const [offset,n] of [[4,size+36],[16,16],[24,audio.sampleRate],[28,audio.sampleRate*channels*2],[40,size]])v.setUint32(offset,n,true)
 for(const [offset,n] of [[20,1],[22,channels],[32,channels*2],[34,16]])v.setUint16(offset,n,true)
 for(let k=0;k<channels;k++){
  const samples=audio.getChannelData(k)
  for(let i=0;i<samples.length;i++)v.setInt16(44+2*(i*channels+k),Math.max(-1,Math.min(1,samples[i]))*32767,true)
 }
 return new Blob([out],{type:'audio/wav'})
}
function writeID() {
  const seed=crypto.randomUUID();
  const now=Date.now().toString(16).padStart(12,"0");
  return now.slice(0,8)+"-"+now.slice(8)+"-7"+seed.slice(15);
}
async function uploadRef(src, signal) {
  const entry=fileRefs.get(src);
  if(fixedID.test(src))return src;
  if(entry?.id && fixedID.test(entry.id))return entry.id;
  if(!entry?.file)throw Error("请重新选择素材");
  const scope=mediaScope();
  const file=entry.file.type.startsWith("audio/") ? await wavFile(entry.file) : entry.file;
  const mime=["audio/wave","audio/x-wav"].includes(file.type)?"audio/wav":file.type;
  const size=file.size;
  if(!mediaTypes.includes(mime)||!size||size>128*1024*1024)throw Error("素材类型或大小不支持");
  const sha256=await sha256Of(await file.arrayBuffer());
  signal.throwIfAborted();
  checkScope(scope);
  const slot="tela.upload."+JSON.stringify([scope,sha256,size,mime]);
  let key=sessionStorage.getItem(slot);
  if(!key){
    key=writeID();
    sessionStorage.setItem(slot,key);
  }
  if(!fixedID.test("vfa1_"+key))throw Error("上传记录无效");
  const intent={mode:"prepare_media",write_id:key,source:{kind:"user_import",project_id:selectedProject},mime,size,sha256};
  let receipt=await sdk.capabilities.call("artifact.write",intent);
  signal.throwIfAborted();
  checkScope(scope);
  if(receipt?.status==="prepared"){
    $("submit").textContent="上传素材…";
    const response=await fetch(sessionPath(receipt.content_path,"uploads",key),{
      method:"PUT",credentials:"same-origin",redirect:"error",cache:"no-store",signal,
      headers:{"Content-Type":"application/octet-stream","X-Artifact-Metadata":JSON.stringify(intent)},body:file
    });
    receipt=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await boundedBytes(response,65536)));
    checkScope(scope);
  }
  if(receipt?.status==="pending")throw Error("素材正在登记，请稍后重试");
  if(receipt?.status==="ambiguous")throw Error("素材存在多个匹配版本，请先确认");
  if(receipt?.status!=="hit"||!fixedID.test(receipt.artifact_id)||receipt.sha256!==sha256||
     receipt.mime!==mime||receipt.size!==size)throw Error("请重新选择同一文件以恢复上传");
  entry.id=receipt.artifact_id;
  sessionStorage.removeItem(slot);
  return entry.id;
}

function material() {
  const keys=slotList[mode()],multi=mode()==='REF2VA'
  $("materials").hidden=!keys.length
  $("slots").classList.toggle('multi',multi)
  $("mentions").hidden=!multi
  $("mentionList").hidden=$("choices").hidden=true
  if(multi){
    $("slots").replaceChildren()
    for(const k of keys)referenceRow(k)
    check()
    return
  }
  $("slots").replaceChildren(
    ...keys.map((k) => {
      const b = btn(
        args[k] ? "✓" : "＋",
        () => {
          pickMaterial(k);
        },
        "ref",
      );
      b.title = args[k] || labels[k];
      b.append(el("small", labels[k]));
      return b;
    }),
  );
  check();
}
function changeParams() {
  const items = [["seed", "随机种子", 0, 2147483647, 1]];
  if (["FaceFix", "Inpaint"].includes(mode()))
    items.push(["denoise", "降噪强度", 0.01, 1, 0.01]);
  const form = el("form");
  for (const [name, title, min, max, step] of items) {
    const label = el("label", title),
      field = el("input");
    Object.assign(field, {
      type: "number",
      required: true,
      name,
      min,
      max,
      step,
      value: args[name],
    });
    label.append(field);
    form.append(label);
  }
  form.append(el("button", "应用参数", "btn primary"));
  form.onsubmit = (e) => {
    e.preventDefault();
    for (const [k, v] of new FormData(form)) args[k] = Number(v);
    $("modal").close();
    check();
  };
  modal("高级参数", form);
}
function custom(id) {
  const n = $(id);
  if (n.selectedIndex !== n.length - 1) return check();
  const form = el("form");
  const dims = id === "size";
  for (const k of dims ? ["width", "height"] : ["seconds"]) {
    const l = el(
        "label",
        { width: "宽度", height: "高度", seconds: "目标秒数" }[k],
      ),
      i = el("input");
    Object.assign(i, {
      name: k,
      type: "number",
      step: dims ? 32 : 0.1,
      min: dims ? 32 : 0.1,
      value: args[k] || { width: 1280, height: 704, seconds: 5 }[k],
      required: true,
    });
    l.append(i);
    form.append(l);
  }
  form.append(el("button", "应用", "btn primary"));
  let applied = false;
  $("modal").onclose = () => {
    if (!applied) n.selectedIndex = 0;
    $("modal").onclose = null;
    check();
  };
  form.onsubmit = (e) => {
    e.preventDefault();
    for (const [k, v] of new FormData(form)) args[k] = Number(v);
    if(dims){args.ratio="自定义";args.quality=null}
    applied = true;
    $("modal").close();
  };
  modal(dims ? "自定义分辨率" : "自定义时长", form);
}
function load(t, open = true) {
  warn("");
  task = t;
  resetReferences(t);
  args = { seed: 1489, denoise: 0.55, ...t?.params };
  $("modes").selectedIndex = Math.max(
    0,
    Object.keys(slotList).indexOf(args.mode),
  );
  $("desc").value = args.prompt || "";
  const follow = args.mode === "REF2VA" && args.source;
  const dims = args.width + "×" + args.height;
  const matched = Array.from($("size").options).findIndex(
    (o) => o.text === dims,
  );
  $("size").selectedIndex = args.width
    ? matched < 0
      ? 8
      : matched
    : follow
      ? 3
      : 0;
  $("length").value = String(args.seconds || (follow ? 0 : 5));
  if ($("length").selectedIndex < 0) $("length").value = "-1";
  material();
  result();
  if (open) go("studio");
  if (
    t?.params?.weights &&
    Object.entries(t.params.weights).some(
      ([k, v]) => profile.capabilities?.inventory?.models?.[k]?.sha256 !== v,
    )
  )
    warn("模型摘要已变化，再次提交将创建独立实验");
}
function result() {
  const t = task,
    id = t?.status === "succeeded" && t.outputArtifactId;
  $("workName").textContent = t?.taskId || "新建视频";
  $("source").textContent = t?.params?.mode || "";
  $("download").hidden = true;
  $("download").removeAttribute("href");
  $("detail").disabled = !t;
  const box = $("screen");
  box.replaceChildren();
  if (id) {
    const v = video(id, true, t.taskId);
    v.onerror = () => {
      if (v.isConnected) {
        box.textContent = "视频读取失败";
        $("download").hidden = true;
        $("download").removeAttribute("href");
      }
    };
    box.append(v);

  } else
    box.textContent = t
      ? t.errorCode || statuses[t.status] || "暂无成片"
      : "视频生成后将在此显示";
}

function syncFilmControls() {
  const strip = $("strip");
  const end = strip.scrollWidth - strip.clientWidth;
  $("prevFilms").hidden = $("nextFilms").hidden = end <= 1;
  $("prevFilms").disabled = strip.scrollLeft <= 1;
  $("nextFilms").disabled = strip.scrollLeft >= end - 1;
}
for (const [id, direction] of [["prevFilms", -1], ["nextFilms", 1]]) {
  $(id).onclick = () => {
    const strip = $("strip");
    strip.scrollBy({left: direction * Math.max(150, strip.clientWidth - 150), behavior: "smooth"});
  };
}
$("strip").addEventListener("scroll", syncFilmControls);
new ResizeObserver(syncFilmControls).observe($("strip"));

let recentState = "loading";
function renderRecent() {
  const strip = $("strip");
  const rows = tasks
    .filter(t => t.status === "succeeded" && t.outputArtifactId)
    .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
  if (!rows.length) {
    const text = recentState === "loading" ? "正在加载最近作品…" :
      profile.projectRequired ? "关联项目后可查看最近作品" : "暂无成片";
    strip.replaceChildren(recentState === "error"
      ? btn("最近作品加载失败，点击重试", refresh, "mut")
      : el("span", text, "mut"));
  } else {
    // Reuse videos during polling so the current scroll position and decoded frames survive.
    const existing = new Map(Array.from(strip.children, node => [node.dataset.key, node]));
    const cards = rows.map(t => {
      const key = t.taskId + ":" + t.outputArtifactId;
      let card = existing.get(key);
      if (!card) {
        card = el("button", null, "film");
        card.dataset.key = key;
        const movie = video(t.outputArtifactId, false, t.taskId);
        movie.onerror = () => card.replaceChildren(el("span", "预览不可用"));
        card.append(movie);
      }
      card.onclick = () => load(t);
      card.title = t.params?.prompt || t.taskId;
      card.setAttribute("aria-label", "编辑视频 " + card.title);
      card.classList.toggle("on", t.taskId === task?.taskId);
      return card;
    });
    if (cards.length !== strip.children.length || cards.some((c, i) => strip.children[i] !== c))
      strip.replaceChildren(...cards);
  }
  syncFilmControls();
}
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme === "dark" ? "dark" : "light";
}
if (sdk?.theme) {
  Promise.resolve(sdk.theme.get()).then(applyTheme).catch(() => {});
  const off = sdk.theme.subscribe(applyTheme);
  window.addEventListener("pagehide", () => { if (typeof off === "function") off(); });
}
const sourceOf = t => t.source === "mcp" ? "MCP 调用" : "UI 创作";
function movieCard(t, date) {
  const card = el("article", null, "work");
  card.tabIndex = 0;
  card.title = t.taskId;
  const shot = el("div", null, "shot"), cap = el("div", null, "cap");
  const tags = el("div", null, "tags"), low = el("div", null, "tags low");
  const spec = el("span", t.params?.mode), duration = el("span", "加载中");
  tags.append(el("b", "已成片"), spec);
  low.append(el("span", sourceOf(t)), duration);
  const v = video(t.outputArtifactId, false, t.taskId);
  v.preload = "auto";
  v.onloadedmetadata = () => {
    const seconds = Math.round(v.duration);
    duration.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
    spec.textContent = [t.params?.mode, v.videoWidth + "×" + v.videoHeight].filter(Boolean).join(" · ");
    v.currentTime = Math.min(.7, v.duration / 2);
  };
  v.onerror = () => {
    shot.classList.add("missing");
    shot.replaceChildren(btn("封面加载失败 · 重试", e => {
      e.stopPropagation();
      card.replaceWith(movieCard(t, date));
    }));
  };
  card.onmouseenter = () => { if (v.readyState >= 2) v.play().catch(() => {}); };
  card.onmouseleave = () => {
    v.pause();
    if (v.readyState) v.currentTime = Math.min(.7, v.duration / 2);
  };
  shot.append(v,tags,low);
  const meta = el("div",null,"meta");
  cardActions(card,meta,t,date);
  cap.append(el("p", t.params?.prompt || t.taskId), meta);
  card.append(shot, cap);
  return card;
}
function clearFilters() {
  filter = "";
  $("modeFilter").value = $("sourceFilter").value = $("query").value = "";
  gallery();
}
for (const name of Object.keys(slotList)) $("modeFilter").append(new Option(name, name));
$("modeFilter").onchange = $("sourceFilter").onchange = gallery;
$("resetGallery").onclick = clearFilters;
$("refreshGallery").onclick = refresh;
$("layout").onclick = () => {
  $("layout").textContent = $("wall").classList.toggle("large") ? "查看 · 大图流" : "查看 · 网格画廊";
};
function stateCard(t, date) {
  const failed = t.status === "failed";
  const active = ["queued", "warming", "running", "archiving"].includes(t.status);
  const card = el("article", null, "work state " + (active ? "active" : failed ? "failed" : "cancelled"));
  const shot = el("div", null, "shot");
  const tags = el("div", null, "tags");
  const low = el("div", null, "tags low");
  const note = el("div", null, "state-note");
  const cap = el("div", null, "cap");
  const meta = el("div", null, "meta");
  const phase = {queued:"等待调度", warming:"正在启动引擎", running:"正在生成视频",
    cancelled:"已停止生成", succeeded:"等待取回成片"};
  const reason = failed
    ? (t.errorCode === "RUNTIME_REJECTED" && t.errorMessage?.includes("403")
      ? "渲染请求被拒绝（403），请检查 GPU 租约" : t.errorCode || "生成失败，请查看任务详情")
    : t.wait_detail || phase[t.status] || "暂无成片";
  tags.append(el("b", t.status === "succeeded" ? "待取回" : statuses[t.status] || t.status),
    el("span", t.params?.mode || "Tela"));
  low.append(el("span", sourceOf(t)));
  const icon = el("i", active ? "…" : failed ? "!" : "×");
  icon.setAttribute("aria-hidden", "true");
  note.append(icon, el("span", reason));
  shot.append(tags, note, low);
  cardActions(card,meta,t,date);
  cap.append(el("p", t.params?.prompt || t.taskId), meta);
  card.append(shot, cap);
  card.title = t.taskId + " · " + reason;
  card.tabIndex = 0;
  return card;
}
function gallery() {
  const mode = $("modeFilter").value, source = $("sourceFilter").value;
  const q = $("query").value.trim().toLowerCase();
  const rows = tasks.filter(t => (!mode || t.params?.mode === mode) &&
    (!source || sourceOf(t) === source) &&
    [t.taskId, t.params?.prompt].join(" ").toLowerCase().includes(q));
  const matches = (t, k) => !k || k === t.status ||
    (k === "running" && ["queued", "warming"].includes(t.status));
  $("navWorksCount").textContent = tasks.length;
  $("filters").replaceChildren(...["", "succeeded", "running", "failed", "cancelled"].map(k => {
    const text = k === "succeeded" ? "已成片" : statuses[k] || "全部";
    const b = btn(text + " " + rows.filter(t => matches(t,k)).length, () => {
      filter = k;
      gallery();
    }, k === filter ? "on" : "");
    b.setAttribute("aria-pressed", k === filter ? "true" : "false");
    return b;
  }));
  const shown = rows.filter(t => matches(t,filter)).sort((a,b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
  $("summary").textContent = "显示 " + shown.length + " 条 · 共 " + tasks.length + " 条记录";
  const wall = $("wall");
  const existing = new Map(Array.from(wall.children, node => [node.dataset.key, node]));
  const cards = [];
  for (const t of shown) {
    const date = new Date(t.createdAt).toLocaleString("zh-CN", {month:"numeric",day:"numeric",hour:"2-digit",minute:"2-digit"});
    if (t.status === "succeeded" && t.outputArtifactId) {
      const key = t.taskId + ":" + t.outputArtifactId;
      const card = existing.get(key) || movieCard(t,date);
      card.dataset.key = key;
      cards.push(card);
      continue;
    }
    cards.push(stateCard(t, date));
  }
  if (!shown.length) {
    const empty = el("div",profile.projectRequired ? "请先选择有权项目以查看作品。" : tasks.length ? "没有符合条件的作品　" : "暂无作品");
    empty.id = "empty";
    if (tasks.length) empty.append(btn("清除筛选",clearFilters));
    cards.push(empty);
  }
  if (wall.children.length !== cards.length || cards.some((c,i) => wall.children[i] !== c))
    wall.replaceChildren(...cards);
}
async function refresh() {
  const seq = ++serial;
  try {
    const data = await api("tasks");
    if (seq !== serial) return;
    if ($("notice").dataset.source === "tasks") warn("");
    if (typeof data.projectRequired === "boolean") profile.projectRequired = data.projectRequired;
    tasks = data.items || [];
    recentState = "ready";
    gallery();
    if (page === "task") {
      const current = tasks.find(t => t.taskId === viewed.taskId);
      if (!current) go("works");
      else if (current.status !== viewed.status || current.outputArtifactId !== viewed.outputArtifactId) openTask(current);
    }
    const latest = task && tasks.find((t) => t.taskId === task.taskId);
    if (task && (!latest || latest.status !== task.status || latest.outputArtifactId !== task.outputArtifactId)) {
      task = latest;
      result();
    }
  } catch (e) {
    if (seq !== serial) return;
    clearOutputs();
    tasks = [];
    gallery();
    if (page === "task") go("works");
    recentState = "error";
    warn(e, "tasks");
  } finally {
    if (seq === serial && page === "studio") renderRecent();
  }
}

async function submit() {
  if (busy || $("submit").disabled) return;
  const m = mode(),
    data = {
      mode: m,
      revision: profile.capabilities.revision,
      version: profile.capabilities.inventory.version,
      prompt: $("desc").value.trim(),
      seed: args.seed,
    };
  if (args.window_frames && args.mode === m) data.window_frames = args.window_frames;
  if (!data.prompt) return warn("请填写提示词");
  if(m==="REF2VA"){
    for(const key of slotList[m])assets(key).forEach((src,i)=>data[refKey(key,i+1)]=src)
    const invalid=[...data.prompt.matchAll(token)].some(([,label,n])=>{
      const key=Object.keys(types).find(k=>types[k][0]===label)
      return +n<1||+n>assets(key).length
    })
    if(invalid||data.prompt.includes("@失效"))return warn("请修复失效的素材引用")
  }else for(const key of slotList[m])if(args[key])data[key]=args[key];
  if (m === "Inpaint" || m === "FaceFix") data.denoise = args.denoise;
  if ($("size").selectedIndex !== 3) {
    const pair =
      $("size").selectedIndex === 8
        ? [args.width, args.height]
        : $("size").value.split("×").map(Number);
    [data.width, data.height] = pair;
  }
  if ($("length").value !== "0")
    data.seconds =
      $("length").value === "-1" ? args.seconds : +$("length").value;
  const required = {
    I2VA: ["first"],
    FL2VA: ["first", "last"],
    FaceFix: ["source", "mask"],
    Inpaint: ["source", "mask"],
    Dub: ["source"],
    Extend: ["source"],
  };
  for (const k of required[m] || [])
    if (!data[k]) return warn("请提供" + labels[k]);
  if (m === "REF2VA" && !data.source && !data.reference && !data.audio)
    return warn("请添加参考素材");
  if (args.example) {
    if (
      m !== "REF2VA" ||
      !data.source ||
      !data.reference ||
      data.seed !== 1489 ||
      data.width ||
      data.seconds ||
      $("desc").value !== profile.capabilities.inventory.crushPrompt
    )
      return warn("案例参数已变化，请重新载入案例或新建视频");
    data.example = "crush";
    data.prompt = $("desc").value;
  }
  if (task && ["succeeded", "failed", "cancelled"].includes(task.status))
    data.parent_task_id = task.taskId;
  const body = JSON.stringify(data);
  if (lastBody !== body) {
    lastKey = crypto.randomUUID();
    lastBody = body;
  }
  busy = true;
  check();
  warn("");
  const {signal} = projectRequests;
  try {
    $("studio").inert=true
    const keys=m==="REF2VA"?roleList(data):slotList[m].filter(key=>data[key]);
    for(const key of keys) {
      data[key]=await uploadRef(data[key], signal);
      if (signal.aborted) return;
    }
    $("submit").textContent = "提交中…";
    const submitted = await api("tasks", {
      tool: "tela.render",
      arguments: data,
      idempotencyKey: lastKey,
    });
    if (signal.aborted) return;
    task = submitted;
    lastBody = "";
    result();
    await refresh();
  } catch (e) {
    if (!signal.aborted) warn(e);
  } finally {
    $("studio").inert=false
    $("submit").textContent="生成视频"
    busy = false;
    check();
  }
}
let events = [],
  eventPage = 0;
function paginate() {
  $("events").replaceChildren(
    ...events
      .slice(10 * eventPage, 10 * eventPage + 10)
      .map((e) => el("p", [e.timestamp, e.reason, e.message].join(" "))),
  );
  $("pagination").textContent =
    "第 " +
    (eventPage + 1) +
    " / " +
    Math.max(1, Math.ceil(events.length / 10)) +
    " 页 · 每页 10 条";
  $("prev").disabled = !eventPage;
  $("next").disabled = (eventPage + 1) * 10 >= events.length;
}
async function logs() {
  const name = $("container").value;
  if (!name) return;
  try {
    const r = await api(
      "engine/workloads/" + encodeURIComponent(name) + "/logs",
    );
    $("logs").textContent = r.text || r.logs || "暂无日志";
  } catch (e) {
    $("logs").textContent = e.message;
  }
}
async function monitor() {
  try {
    profile = await api("profile");
    check();
    const snapshot = profile.capabilities?.inventory;
    $("models").replaceChildren(
      el(
        "strong",
        snapshot
          ? [
              "Tela " + snapshot.version,
              snapshot.node,
              "空闲显存 " + (snapshot.freeMiB ?? "—") + " MiB",
              snapshot.sampledAt,
            ]
              .filter(Boolean)
              .join(" · ")
          : "环境清单不可用",
      ),
      ...Object.entries(snapshot?.models || {}).map(([k, v]) =>
        el("p", k + " · " + (v.available ? v.sha256 : "缺失")),
      ),
    );
    const { items = [] } = await api("engine/workloads");
    const running = items.filter((r) => r.status?.replicas > 0);
    const inv = profile.capabilities?.inventory;
    $("stats").replaceChildren(
      ...[
        "运行中 " + running.length + " / " + items.length,
        inv ? inv.gpu + " · " + inv.driver : "设备未探测",
        items.find((r) => r.status?.leaseHolder)?.status.leaseHolder ||
          "未持有租约",
      ].map((x) => el("div", x, "engine-card")),
    );
    $("workers").replaceChildren();
    $("container").replaceChildren();
    events = [];
    eventPage = 0;
    for (const row of items) {
      const w = row.workload,
        s = row.status || {},
        live = s.replicas > 0,
        tr = el("tr"),
        ops = el("td");
      const path = "engine/workloads/" + encodeURIComponent(w.name);
      if (profile.canManage && !row.error)
        ops.append(
          btn(live ? "■" : "▶", async () => {
            try {
              await api(path + (live ? "/stop" : "/start"), {});
              await monitor();
            } catch (e) {
              warn(e);
            }
          }),
        );
      tr.append(
        el("td", w.displayName || w.name),
        el(
          "td",
          row.error
            ? "异常"
            : !live
              ? "休眠"
              : s.readyReplicas
                ? "运行中"
                : "启动中",
        ),
        el(
          "td",
          "CPU " +
            (s.cpu || "—") +
            " · 内存 " +
            (s.memory || "—") +
            " · GPU " +
            (s.gpu || "—"),
        ),
        el(
          "td",
          s.startedAt
            ? Math.floor((Date.now() - Date.parse(s.startedAt)) / 1000) + " 秒"
            : "—",
        ),
        ops,
      );
      $("workers").append(tr);
      $("container").append(new Option(w.name, w.name));
      events.push(...((await api(path + "/events")).items || []));
    }
    events = events.slice(0, 50);
    paginate();
    await logs();
  } catch (e) {
    warn(e);
  }
}
let worksScroll;
function go(p, reload = true) {
  if (page === "works" && p === "task") {
    worksScroll = [];
    for (let node = $("works"); node; node = node.parentElement)
      if (node.scrollTop) worksScroll.push([node,node.scrollTop]);
    for (const [node] of worksScroll) node.scrollTop = 0;
  }
  if (p === "works" && page === "task") {
    if (!sdk?.navigation && taskIdFromHash()) {
      try {
        history.replaceState(null, "", returnHash && !returnHash.includes("/tasks/") ? returnHash : "#/apps/tela/works");
      } catch {}
    }
    if (worksScroll)
      requestAnimationFrame(() => worksScroll.forEach(([node,y]) => node.scrollTop = y));
  }
  page = p;
  if (p === "task") $("taskPage").scrollTop = 0;
  $("taskPage").hidden = p !== "task";
  if (p !== "task") $("taskPage").replaceChildren();
  document.querySelectorAll("video,audio").forEach(node => node.pause());
  document
    .querySelectorAll(".page-tab")
    .forEach((b) => b.classList.toggle("active", b.dataset.page === (p === "task" ? "works" : p)));
  $("works").hidden = p !== "works";
  $("studio").hidden = p !== "studio";
  $("pageEngine").hidden = p !== "engine";
  $("headerBreadcrumb").textContent =
    p === "works" ? "MiniMax H3 · 视频生成与编辑" : p === "engine" ? "/ 引擎监控" : "/ 创建与编辑";
  if (p === "task") {
    const back = btn("我的作品",() => go("works"),"crumbLink");
    const current = el("span","任务详情");
    current.setAttribute("aria-current","page");
    $("headerBreadcrumb").replaceChildren(" / ",back," / ",current);
  }
  if (p !== "studio") $("screen").querySelector("video")?.pause();
  if (p === "engine") monitor();
  if (p === "studio") renderRecent();
  if (reload && (p === "works" || p === "studio")) refresh();
}
const terminal = t => ["failed","cancelled","succeeded"].includes(t.status);
const menu = $("taskMenu");
function cancelQueued(t) {
  return api("tasks/" + encodeURIComponent(t.taskId) + "/cancel", undefined, "POST")
    .then(refresh).catch(e => warn(e));
}
function cardActions(card, meta, t, date) {
  card.onclick = () => openTask(t);
  card.onkeydown = e => {
    if (e.target === card && ["Enter"," "].includes(e.key)) {
      e.preventDefault();
      openTask(t);
    }
  };
  const more = btn("•••", e => {
    e.stopPropagation();
    const rect = more.getBoundingClientRect();
    const remove = btn("删除任务", () => confirmRemoval(t), "danger");
    remove.disabled = !terminal(t);
    menu.replaceChildren(t.status === "queued" ? btn("取消排队", () => cancelQueued(t))
      : btn("编辑视频", () => load(t)), remove);
    menu.hidden = false;
    menu.style.left = Math.max(4, rect.right - menu.offsetWidth) + "px";
    menu.style.top = (rect.bottom + menu.offsetHeight > innerHeight
      ? rect.top - menu.offsetHeight : rect.bottom) + "px";
  });
  more.setAttribute("aria-label","更多操作");
  meta.append(el("span", date), more);
}
document.addEventListener("click", () => menu.hidden = true);
document.addEventListener("keydown", e => { if (e.key === "Escape") menu.hidden = true; });
$("cleanup").onclick = () => confirmRemoval();
function confirmRemoval(single) {
  const note = el("p",single ? "仅从项目列表移除此任务，保留成片、素材与历史关联。" :
    "包含当前项目筛选外的失败和已取消任务。保留成片、素材和进行中任务。");
  const controls = el("div","", "confirmActions");
  const groups = el("div");
  let selected = single ? [single] : [];
  const confirm = btn("", async () => {
    confirm.disabled = true;
    try {
      const data = await api("tasks/remove", {items:selected.map(t => ({id:t.taskId,status:t.status}))});
      $("modal").close();
      if (page === "task" && data.removed) go("works");
      await refresh();
      if (data.skipped) modal("部分任务已保留", el("p",data.reasons.join(" · ")));
    } catch(e) { note.textContent = e.message; confirm.disabled = false; }
  }, "primary");
  function update() {
    confirm.textContent = (single ? "确认删除" : "确认清理") + " · " + selected.length + " 项";
    confirm.disabled = !selected.length;
  }
  if (single) groups.append(el("p",single.params?.prompt || single.taskId));
  else for (const status of ["failed","cancelled"]) {
    const label = el("label",null,"cleanupChoice"), box = el("input");
    const rows = tasks.filter(t => t.status === status);
    box.type = "checkbox";
    box.disabled = !rows.length;
    box.onchange = () => {
      selected = box.checked ? selected.concat(rows) : selected.filter(t => t.status !== status);
      update();
    };
    label.append(box,el("span",statuses[status] + " · " + rows.length + " 项"));
    groups.append(label);
  }
  update();
  controls.append(btn("取消",() => $("modal").close()),confirm);
  modal(single ? "删除视频任务" : "清理视频任务", note, groups, controls);
}
let viewed;
function openTask(t) {
  viewed = t;
  const targetHash = "#/apps/tela/tasks/" + encodeURIComponent(t.taskId);
  if (!sdk?.navigation && location.hash !== targetHash) {
    if (!taskIdFromHash()) returnHash = location.hash;
    try {
      history.replaceState(null, "", targetHash);
    } catch {}
  }
  go("task");
  const grid = el("div",null,"takeGrid"), viewer = el("div",null,"takeViewer");
  const info = el("aside",null,"takeInfo"), dl = el("dl"), actions = el("div",null,"takeActions");
  const a = t.params || {};
  grid.append(viewer,info);
  $("taskPage").replaceChildren(grid);
  info.append(el("h3","任务详情"),el("small","提示词"),el("p",a.prompt || "—"),dl);
  const row = (key,value) => { if (value != null && value !== "") dl.append(el("dt",key),el("dd",value)); };
  row("状态",statuses[t.status]);
  row("能力",a.mode);
  row("分辨率",a.width && a.height ? a.width+" × "+a.height : "跟随源片");
  row("时长",a.seconds ? a.seconds+" 秒" : "跟随源片");
  row("种子",a.seed);
  row("来源",sourceOf(t));
  row("创建时间",new Date(t.createdAt).toLocaleString("zh-CN"));
  if (t.parentTaskId) {
    const parent = tasks.find(x => x.taskId === t.parentTaskId);
    if (parent) info.append(btn("原任务",() => openTask(parent)));
  }
  const shelf = el("div",null,"inputShelf");
  const roles = (a.mode === "REF2VA" ? roleList(a) : slotList[a.mode] || []).filter(k => a[k]);
  if (roles.length) info.append(el("h4","输入素材"),shelf);
  function attach(node,blob) {
    const src = URL.createObjectURL(blob);
    urls.set(node,src);
    node.src = src;
    node.onplay = () => grid.querySelectorAll("video,audio").forEach(x => { if (x !== node) x.pause(); });
    return src;
  }
  for (const role of roles) {
    const [kind,num="1"]=role.split("_")
    const title=a.mode==="REF2VA"?"参考"+types[kind][0]+num:kind==="source"?"源视频":labels[role]
    const item = el("div"), slot = el("span","加载中…");
    item.append(el("strong",title),slot);
    shelf.append(item);
    readMovie(t.taskId,role).then(blob => {
      if (!item.isConnected) return;
      const image = blob.type.startsWith("image/");
      const media = el(image ? "img" : blob.type.startsWith("audio/")?"audio":"video");
      media.onerror = () => item.replaceChildren(el("span",title+" 无法预览，请重新选择"));
      if (image) {
        media.alt = title;
        const zoom = btn("",() => modal(title,media.cloneNode()),"zoomRef");
        zoom.append(media);
        slot.replaceWith(zoom);
      } else {
        media.controls = true;
        media.playsInline = true;
        slot.replaceWith(media);
        if (role === "source" && !a.audio && !a.source_2 && ["REF2VA","Extend","Inpaint","FaceFix"].includes(a.mode)) {
          if (blob.hasAudio) {
            const audio = el("audio"), track = el("div");
            audio.controls = true;
            track.append(el("strong","参考音频 · 源片音轨"),audio);
            shelf.append(track);
            attach(audio,blob);
          }
        }
      }
      attach(media,blob);
    }).catch(() => slot.textContent = "素材不可用，请重新选择");
  }
  if (terminal(t)) actions.append(btn("重拍",() => load(t),"primary"));
  if (t.status === "queued") actions.append(btn("取消排队",() => cancelQueued(t)));
  actions.append(btn("编辑视频",() => load(t)));
  if (terminal(t)) actions.append(btn("删除任务",() => confirmRemoval(t),"bad"));
  const audit = el("details");
  audit.append(el("summary","任务参数与执行记录"),el("pre",JSON.stringify({taskId:t.taskId,parent:t.parentTaskId,params:a,outputs:t.stageOutputs},null,2)));
  info.append(actions,audit);
  if (t.status === "succeeded" && t.outputArtifactId) {
    viewer.textContent = "成片加载中…";
    readOutput(t.taskId, t.outputArtifactId).then(blob => {
      if (!viewer.isConnected) return;
      checkScope(outputInfo.get(blob).scope);
      const v = el("video"), save = el("a","下载视频");
      v.controls = true;
      v.playsInline = true;
      viewer.replaceChildren(v);
      attach(v,blob);
      trackOutput(v,blob,save);
      actions.append(save);
    }).catch(() => viewer.replaceChildren(btn("成片读取失败 · 重试",() => openTask(t))));
  } else {
    const state = el("div",statuses[t.status],"takeEmpty");
    state.append(el("div",t.errorMessage || t.errorCode || t.wait_detail || ""));
    viewer.append(state);
  }
}
$("detail").onclick = () => { if (task) openTask(task); };
$("container").onchange = logs;
$("refresh").onclick = monitor;
$("prev").onclick = () => {
  eventPage--;
  paginate();
};
$("next").onclick = () => {
  eventPage++;
  paginate();
};
$("create").onclick = () => load(null);
$("modes").onchange = material;
$("more").onclick = changeParams;
$("query").oninput = gallery;
$("submit").onclick = submit;
for (const id of ["size", "length"]) $(id).onchange = () => custom(id);
document
  .querySelectorAll(".page-tab")
  .forEach((b) => (b.onclick = () => go(b.dataset.page)));
function syncProjectSelect() {
  const sel = $("projectFilter");
  if (!sel) return;
  sel.replaceChildren();
  if (boundProjectId) {
    const item = availableProjects.find((p) => p.projectId === boundProjectId);
    sel.append(new Option(item ? item.name : boundProjectId, boundProjectId));
    sel.value = boundProjectId;
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  sel.append(new Option("请选择项目…", ""));
  for (const item of availableProjects) {
    sel.append(new Option(item.name || item.projectId, item.projectId));
  }
  if (selectedProject && !availableProjects.some((p) => p.projectId === selectedProject)) {
    selectedProject = "";
    try { sessionStorage.removeItem("tela.projectId"); } catch {}
  }
  sel.value = selectedProject;
}
async function loadProjects() {
  const {signal} = projectRequests;
  try {
    const data = await api("projects", undefined, "GET", true);
    if (signal.aborted) return;
    boundProjectId = data.boundProjectId || profile.boundProjectId || "";
    availableProjects = Array.isArray(data.items) ? data.items : [];
    if (boundProjectId) selectedProject = boundProjectId;
    syncProjectSelect();
    profile.projectRequired = !(boundProjectId || selectedProject);
  } catch (error) {
    if (signal.aborted) return;
    warn(error, "projects");
    boundProjectId = profile.boundProjectId || "";
    if (boundProjectId) selectedProject = boundProjectId;
    syncProjectSelect();
  }
}
let routeEpoch = 0;
function selectProject(id) {
  ++serial;
  projectRequests.abort();
  projectRequests = new AbortController();
  clearOutputs();
  $("modal").close();
  $("inside").replaceChildren();
  $("taskPage").replaceChildren();
  releaseMovies();
  if (selectedProject !== id) lastBody = "";
  selectedProject = id;
  tasks = [];
  viewed = null;
  profile.projectRequired = !id;
  load(null, false);
  clearFilters();
  renderRecent();
  try {
    if (id) sessionStorage.setItem("tela.projectId", id);
    else sessionStorage.removeItem("tela.projectId");
  } catch {}
  syncProjectSelect();
}
$("projectFilter").onchange = () => {
  if (boundProjectId) return;
  ++routeEpoch;
  selectProject($("projectFilter").value);
  go("works");
};
async function followRoute() {
  const epoch = ++routeEpoch;
  const directId = taskIdFromHash();
  if (!directId) return go("works");
  ++serial;
  try {
    // The caller's last selection must not override an authorized deep link.
    const t = await api("tasks/" + encodeURIComponent(directId), undefined, "GET", true);
    if (epoch !== routeEpoch) return;
    if (!t?.projectId || t.taskId !== directId || (boundProjectId && boundProjectId !== t.projectId))
      throw Error("任务不可用");
    if (!availableProjects.some(p => p.projectId === t.projectId))
      availableProjects.push({ projectId: t.projectId, name: t.projectId });
    selectProject(t.projectId);
    openTask(t);
    refresh();
  } catch (error) {
    if (epoch !== routeEpoch) return;
    go("works");
    warn(error, "detail");
  }
}
$("submit").disabled = true;
(async () => {
  try {
    const {signal} = projectRequests;
    profile = await api("profile");
    if (signal.aborted) return;
    load(null, false);
    await loadProjects();
    if (signal.aborted) return;
    check();
    const unsubscribe = sdk?.navigation?.subscribe?.(followRoute);
    if (unsubscribe) window.addEventListener("pagehide", unsubscribe, {once:true});
    await followRoute();
    if (!profile.capabilities?.available)
      warn("环境清单不可用，请检查引擎配置");
  } catch (e) {
    warn(e);
  } finally {
    host?.dashboardHost?.ready?.();
  }
})();
const poll = setInterval(() => {
  if (
    !document.hidden &&
    page !== "engine" &&
    tasks.some((t) => ["queued", "warming", "running", "archiving"].includes(t.status))
  )
    refresh();
}, 4000);
window.addEventListener("pagehide", () => clearInterval(poll));
