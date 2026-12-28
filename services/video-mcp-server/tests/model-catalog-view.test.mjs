import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

test('default channel view follows channel order and shows supplier tiers separately from team limits', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML: '', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const profile = max_resolution => ({ mode: 'video_generation', max_resolution, resolutions: [max_resolution],
    duration_seconds: null, duration_choices_seconds: [], aspect_ratios: [], input_limits: null,
    audio_input: 'unknown', audio_output: 'unknown', review_status: 'pending', verification_status: 'unverified' });
  const model = (id, name, supplier, team, upstream_model_id = id) => ({ id, display_name: name,
    business_type: 'video_generation', description: '', identity_review: 'pending', billing_modes: [],
    upstream_model_id, supplier_profiles: supplier ? [profile(supplier)] : [], team_profiles: team ? [profile(team)] : [] });
  const hf = { id: 'higgsfield', display_name: 'Higgsfield', models: [
    model('seedance', 'Seedance 2.5', '1080p', '720p'),
    model('genjutsu', 'Higgsfield Genjutsu', '1080p', null, null),
    model('h3', 'MiniMax H3', '2K', null),
  ] };
  // Global groups intentionally place H3 first, as shared identities used to do.
  view.set({ state: 'ready', snapshot_id: 'one', channels: [hf], conflicts: [],
    groups: ['h3', 'genjutsu', 'seedance'].map(id => ({ id, entries: [{ channel_id: 'higgsfield', entry_id: id }] })) });
  assert.equal(view.filters.view, 'channels');
  assert.ok(root.innerHTML.indexOf('按渠道查看') < root.innerHTML.indexOf('按模型查看'));
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.ok(html.indexOf('<h3>Seedance 2.5</h3>') < html.indexOf('<h3>Higgsfield Genjutsu</h3>'));
  assert.ok(html.indexOf('<h3>Higgsfield Genjutsu</h3>') < html.indexOf('<h3>MiniMax H3</h3>'));
  assert.match(html, /class="channel-group-header"[\s\S]*<h2>Higgsfield<\/h2>/);
  assert.doesNotMatch(html, /class="catalog-channels"/);
  assert.doesNotMatch(html, /Higgsfield · 1080p/);
  assert.match(html, /aria-label="输出规格胶囊"><span>1080p<\/span>/);
  assert.match(html, /aria-label="输出规格胶囊"><span>2K<\/span>/);
  assert.doesNotMatch(html, /24FPS|≤ 50MB/);
  assert.doesNotMatch(html, /模型 ID|端点 ID/);
  view.filters.view = 'models';
  view.set({ ...view.data, snapshot_id: 'two' });
  assert.equal(view.filters.view, 'models');
});

test('fal H3 modes share one card without borrowing quotas or claiming a task-size maximum', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML:'', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const make = (mode,suffix,name,limit) => ({ id:`fal-h3-${suffix}`, display_name:`MiniMax H3 · ${name}`,
    business_type:'video_generation', description:'', identity_review:'pending', billing_modes:[],
    upstream_model_id:`minimax/h3/${suffix}`, supplier_profiles:[{ mode, max_resolution:'2K', duration_seconds:null,
      duration_choices_seconds:[], aspect_ratios:[], input_limits:null, audio_input:'unknown', audio_output:'unknown',
      review_status:'pending', verification_status:'unverified' }],
    team_profiles:limit?[{ mode, max_resolution:'480p', duration_seconds:null, duration_choices_seconds:[],
      aspect_ratios:['16:9'], input_limits:limit, audio_input:'supported', audio_output:'unknown',
      review_status:'pending', verification_status:'unverified' }]:[] });
  const fal = { id:'fal', display_name:'fal.ai', models:[
    make('text_to_video','text-to-video','文生视频',null),
    make('image_to_video','image-to-video','图生视频',null),
    make('reference_to_video','reference-to-video','参考生视频',{ images:9,videos:3,audio_files:3 })
  ] };
  view.set({ state:'ready',snapshot_id:'h3',channels:[fal],conflicts:[],
    execution:{ fal:Object.fromEntries(fal.models.map((m,i)=>[m.id,{state:i===2?'adapter_connected_unverified':'catalog_only'}])) },
    groups:fal.models.map(m=>({id:m.id,entries:[{channel_id:'fal',entry_id:m.id}]})) });
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.equal((html.match(/data-catalog-card/g) || []).length,1);
  assert.match(html, /<h3>MiniMax H3<\/h3>/);
  assert.match(html, /<strong>T2V<\/strong>/);
  assert.match(html, /<strong>I2V<\/strong>/);
  assert.match(html, /<strong>R2V<\/strong>/);
  assert.match(html, /视频参考输入<\/span><strong>支持参考视频 · 适配器准入 3 段<\/strong>/);
  assert.doesNotMatch(html, /单次任务最大容量/);
  assert.match(html, /1 个端点已接入执行适配 · 2 个仅目录收录/);
  assert.doesNotMatch(html, /端点 ID|<code>minimax\/h3/);
  assert.doesNotMatch(html, /≤ 50MB|24FPS/);
  assert.match(nodes['[data-catalog-count]'].textContent, /1 张模型卡 \/ 3 条能力/);
  view.filters.query = '图生视频';
  view.renderResults();
  assert.equal((nodes['[data-catalog-results]'].innerHTML.match(/data-catalog-card/g) || []).length,1);
  assert.doesNotMatch(nodes['[data-catalog-results]'].innerHTML, /<strong>T2V<\/strong>/);
});

test('fal H3 Max displays discovered endpoints without claiming paid execution', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML:'', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const model = { id:'fal-h3max-ref', display_name:'MiniMax H3 Max · 参考生视频',
    business_type:'video_generation', description:'参考生视频', identity_review:'approved',
    billing_modes:['provider_billed'], upstream_model_id:'minimax/h3-max/reference-to-video',
    supplier_profiles:[], team_profiles:[] };
  const names = ['3D to Video','Camera Controls','Director','Extend Video Max','Image to Video Max',
    'Insert Video Max','Lip Sync Max','Recast Max','Reference Director','Reference to Video Max',
    'Relight Max','Text to Video Max'];
  const capabilities = names.map((display_name, index) => ({
    capability_id:`video.h3max.${index}`, model_id:'minimax/h3-max', display_name,
    endpoint_id:`minimax/h3-max/${index}`, execution_state:'catalog_only',
    source_url:`https://fal.ai/models/minimax/h3-max/${index}/api`,
    protocol:index===2||index===8?'websocket':'queue',
    output_resolutions:index===5?['480p','768p']:index===6?['480P','768P','1080P','2K']:['480P','768P','1080P']
  }));
  const data = { state:'ready', snapshot_id:'unchanged',
    channels:[{ id:'fal', display_name:'fal.ai', models:[model] }], conflicts:[],
    groups:[{id:model.id,entries:[{channel_id:'fal',entry_id:model.id}]}],
    execution:{ fal:{[model.id]:{state:'catalog_only'}} },
    channel_capabilities:{fal:{schema_version:1,channel_id:'fal',version:'one',capabilities}} };
  view.set(data);
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.match(html, /<h3>MiniMax H3 Max<\/h3>/);
  assert.doesNotMatch(html, /模型 ID|端点 ID|<code>minimax\/h3-max/);
  assert.equal((html.match(/class="cap-pill"/g) || []).length,12);
  assert.match(html, /Insert Video Max[\s\S]*最高输出：768p/);
  assert.match(html, /Lip Sync Max[\s\S]*最高输出：2K/);
  assert.match(html, /12 个端点已纳入只读能力目录 · 暂不可提交/);
  assert.doesNotMatch(html, /12 个端点已接入执行适配/);
  assert.doesNotMatch(html, /官方 Schema|href="https:\/\/fal\.ai\//);
  const connected = capabilities.map((item, index) => index === 6 ? {...item,
    endpoint_id:'minimax/h3-max/lip-sync/image-to-video',
    execution_state:'adapter_connected_unverified',
    input_summary:'一张人物图 · 一段5–15秒音频',
    output_summary:'与音轨等长的视频 · VF适配480P／768P'} : item);
  view.set({...data, channel_capabilities:{fal:{...data.channel_capabilities.fal,
    version:'lip-connected', capabilities:connected}}});
  const adaptedHtml = nodes['[data-catalog-results]'].innerHTML;
  assert.match(adaptedHtml, /1 个端点已接入执行适配 · 11 个仅目录收录/);
  assert.match(adaptedHtml, /Lip Sync Max[\s\S]*供应商最高输出：2K/);
  assert.match(adaptedHtml, /一张人物图 · 一段5–15秒音频；与音轨等长的视频 · VF适配480P／768P/);
  assert.equal((adaptedHtml.match(/执行适配已接入，真实生成待验证/g) || []).length, 1);
  assert.equal((adaptedHtml.match(/仅目录收录，暂不可提交/g) || []).length, 11);
  const second = {...model,id:'fal-h3max-camera',display_name:'MiniMax H3 Max · Camera Controls',
    upstream_model_id:'minimax/h3-max/camera-controls'};
  view.set({...data,snapshot_id:'with-second-entry',
    channels:[{...data.channels[0],models:[model,second]}],
    groups:[...data.groups,{id:second.id,entries:[{channel_id:'fal',entry_id:second.id}]}]});
  assert.equal((nodes['[data-catalog-results]'].innerHTML.match(/data-catalog-card/g) || []).length,1);
  view.filters.query = 'Camera Controls';
  view.renderResults();
  assert.match(nodes['[data-catalog-results]'].innerHTML, /<h3>MiniMax H3 Max<\/h3>/);
  view.set({...data,channel_capabilities:{fal:{...data.channel_capabilities.fal,version:'two',capabilities:[]}}});
  assert.doesNotMatch(nodes['[data-catalog-results]'].innerHTML, /12 个端点已纳入只读能力目录/);
});

test('fal catalog renders sourced mode and input/output specs without old deployment fixtures', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML:'', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const profile = (mode, max_resolution, input_guidance = null) => ({
    mode, max_resolution, duration_seconds:{minimum:5,maximum:15}, duration_choices_seconds:[],
    aspect_ratios:['adaptive','16:9'], input_limits:mode === 'reference_to_video'
      ? {images:9,videos:3,audio_files:3} : null, audio_input:'supported', audio_output:'supported',
    review_status:'approved', verification_status:'verified', input_guidance
  });
  const model = (mode, suffix, name, resolution, guidance = null) => ({
    id:`fal-h3-${suffix}`, display_name:`MiniMax H3 · ${name}`, business_type:'video_generation',
    description:'已核对的供应商规格', identity_review:'approved', billing_modes:['provider_billed'],
    upstream_model_id:`minimax/h3/${suffix}`, supplier_profiles:[profile(mode,resolution,guidance)], team_profiles:[]
  });
  const channel = { id:'fal', display_name:'fal.ai', models:[
    model('text_to_video','text-to-video','文生视频','2K'),
    model('image_to_video','image-to-video','图生视频','2K'),
    model('reference_to_video','reference-to-video','参考生视频','1080p',{
      source_url:'https://fal.ai/models/minimax/h3/reference-to-video/api',
      reference_quota:'最多 9 图、3 视频、3 音频，合计 ≤12 件',
      capacity:'图片 ≤30 MB/张；视频合计 <50 MB；音频 ≤15 MB/个'
    })
  ] };
  const view = new context.VideoCatalogView(root, async () => ({}));
  view.set({ state:'ready',snapshot_id:'official-parameters',channels:[channel],conflicts:[],execution:{fal:{}},
    groups:channel.models.map(model=>({ id:model.id, entries:[{channel_id:'fal',entry_id:model.id}] })) });
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.match(html, /<strong>T2V<\/strong>/);
  assert.match(html, /<strong>I2V<\/strong>/);
  assert.equal((html.match(/class="cap-pill"><strong>R2V<\/strong>/g) || []).length,1);
  assert.match(html, /最多 9 图、3 视频、3 音频，合计 ≤12 件/);
  assert.doesNotMatch(html, /参考文件配额|<div class="catalog-profile"><strong>(T2V|I2V|R2V)<\/strong>|无需参考附件|此模式不接收参考附件/);
  assert.doesNotMatch(html, /官方资料|官方来源|官方未|所查官方|未公布|未公开/);
  assert.match(html, /图片 ≤30 MB\/张；视频合计 &lt;50 MB；音频 ≤15 MB\/个/);
  assert.doesNotMatch(html, /href="https:\/\/fal.ai/);
  assert.doesNotMatch(html, /待验证|待核实|各模式见详情|满额实测/);
  assert.match(html, /图像 9 · 视频 3 · 音频 3/);
  assert.match(html, /1080p/);
  assert.match(html, /自适应 \/ 16:9/);
  assert.match(html, /支持 \/ 支持/);
  assert.doesNotMatch(html, /单次任务最大容量/);
});

test('fal cards distinguish the one adapted endpoint from catalog-only entries', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML: '', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const model = (id, name) => ({ id, display_name:name, business_type:'video_generation', description:'',
    identity_review:'pending', billing_modes:[], upstream_model_id:id, supplier_profiles:[], team_profiles:[] });
  const fal = { id:'fal', display_name:'fal.ai', models:[model('ref','H3 参考生'),model('text','H3 文生')] };
  view.set({ state:'ready', snapshot_id:'fal-one', channels:[fal], conflicts:[],
    execution:{ fal:{ ref:{ state:'adapter_connected_unverified' }, text:{ state:'catalog_only' } } },
    groups:fal.models.map(item=>({id:item.id,entries:[{channel_id:'fal',entry_id:item.id}]})) });
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.match(html, /执行适配已接入 · 调用受组织授权与额度限制/);
  assert.match(html, /仅目录收录 · 暂不可提交/);
  assert.doesNotMatch(html, /可生成/);
  view.set({ ...view.data, execution:{ fal:{
    ref:{ state:'adapter_disconnected' }, text:{ state:'catalog_only' }
  } } });
  assert.match(nodes['[data-catalog-results]'].innerHTML, /服务未连接，暂不可提交/);
});

test('a disabled Draft capability shows its safe reason while other Higgsfield models remain connected', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML:'', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const models = [['draft','Seedance 2.5 Draft'],['wan','Wan 3.0']].map(([id,display_name]) => ({
    id, display_name, business_type:'video_generation', description:'', identity_review:'pending',
    billing_modes:[], upstream_model_id:id, supplier_profiles:[], team_profiles:[] }));
  const data = { state:'ready', snapshot_id:'draft-disabled', conflicts:[],
    channels:[{id:'higgsfield', display_name:'Higgsfield', models}],
    groups:models.map(model => ({id:model.id,entries:[{channel_id:'higgsfield',entry_id:model.id}]})),
    execution:{higgsfield:{draft:{state:'disabled',can_submit:false,reason_code:'provider_not_found'},
      wan:{state:'adapter_connected_unverified',can_submit:true}}} };
  view.set(data);
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.match(html, /供应商暂不提供此模型操作，请选择其他可用模型/);
  assert.match(html, /Wan 3.0[\s\S]*执行适配已接入 · 调用受组织授权与额度限制/);
  assert.doesNotMatch(html, /供应商已停止此模型/);
  view.set({...data, execution:{higgsfield:{...data.execution.higgsfield,
    draft:{state:'disabled',can_submit:false,reason_code:'private-upstream-body'}}}});
  assert.match(nodes['[data-catalog-results]'].innerHTML, /渠道能力已停用 · 暂不可提交/);
  assert.doesNotMatch(nodes['[data-catalog-results]'].innerHTML, /private-upstream-body/);
});

test('local H3-Regenerate-2K card renders VSR2VA capability badge, 2K output pill, and ready execution status', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML: '', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const regen = {
    id: 'local-h3-regenerate-2k-ic',
    model_id: 'open-h3-regenerate-2k-ic',
    display_name: 'H3-Regenerate-2K',
    business_type: 'video_upscale',
    description: '基于 H3 Singularity DiT 与 3D Latent Upscaling 的 2K 音视频同步重生成',
    identity_review: 'pending',
    billing_modes: ['local_resources'],
    upstream_model_id: 'open-h3-regenerate-2k-ic',
    execution_status: 'ready',
    supplier_profiles: [],
    team_profiles: [{
      mode: 'video_upscale',
      resolutions: ['2K'],
      max_resolution: '2K',
      duration_seconds: { minimum: 4, maximum: 15 },
      duration_choices_seconds: [],
      aspect_ratios: ['21:9', '16:9', '4:3', '1:1', '3:4', '9:16', 'adaptive'],
      input_limits: { images: 0, videos: 1, audio_files: 0 },
      audio_input: 'supported',
      audio_output: 'supported',
      review_status: 'pending',
      verification_status: 'unverified',
    }],
  };
  view.set({
    state: 'ready',
    snapshot_id: 'local-v0-1-2',
    channels: [{ id: 'local', display_name: '本地', models: [regen] }],
    conflicts: [],
    groups: [{ id: 'entry:local:local-h3-regenerate-2k-ic', entries: [{ channel_id: 'local', entry_id: regen.id }] }],
  });
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.match(html, /<h3>H3-Regenerate-2K<\/h3>/);
  assert.match(html, /<strong>VSR2VA<\/strong> 超分音视频/);
  assert.doesNotMatch(html, /<strong>V2V<\/strong>/);
  assert.match(html, /aria-label="输出规格胶囊"><span>2K<\/span><span>4S-15S<\/span>/);
  assert.match(html, /执行适配已就绪/);
  assert.match(html, /data-open-operator="video-engine-cluster"[^>]*>打开算子 ↗<\/button>/);
});

test('local operator cards render exact 4 operator targets while cloud and unsplit local cards never render operator buttons', () => {
  const calls = [];
  let clickHandler = null;
  const context = vm.createContext({
    URL,
    $wujie: {
      props: {
        appSDK: {
          capabilities: {
            call: async (cap, payload) => {
              calls.push({ cap, payload });
              return { ok: true };
            },
          },
        },
      },
    },
  });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = {
    innerHTML: '',
    addEventListener(type, fn) { if (type === 'click') clickHandler = fn; },
    removeEventListener() {},
    querySelectorAll: () => [],
    querySelector: selector => nodes[selector] ??= {},
  };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const mkModel = (id, model_id, display_name, business_type = 'video_generation') => ({
    id,
    model_id,
    display_name,
    business_type,
    description: display_name,
    identity_review: 'approved',
    billing_modes: ['local_resources'],
    upstream_model_id: model_id,
    execution_status: 'ready',
    supplier_profiles: [],
    team_profiles: [],
  });
  const localModels = [
    mkModel('local-h3', 'minimax-h3', 'MiniMax H3'),
    mkModel('local-h3-regenerate-2k-ic', 'open-h3-regenerate-2k-ic', 'H3-Regenerate-2K', 'video_upscale'),
    mkModel('local-rife', 'rife', 'RIFE', 'frame_interpolation'),
    mkModel('local-depth-anything', 'video-depth-anything', 'Video Depth Anything', 'depth_estimation'),
    mkModel('local-latentsync-1-6', 'latentsync-1.6', 'LatentSync 1.6', 'video_editing'),
    mkModel('local-h3-character-swap', 'h3-character-swap', 'MiniMax H3 Character Swap', 'video_editing'),
    mkModel('local-h3-motion-transfer', 'h3-motion-transfer', 'MiniMax H3 Motion Transfer', 'motion_control'),
    mkModel('local-seedvr2', 'seedvr2', 'SeedVR2', 'video_upscale'),
    mkModel('local-h3-latent-upscaler', 'h3-latent-upscaler', 'H3 Latent Upscaler', 'video_processing'),
    mkModel('comfyui:wan22', 'comfyui:wan22', 'ComfyUI Wan 2.2'),
  ];
  const cloudModels = [
    mkModel('h3', 'minimax-h3', 'MiniMax H3'),
    mkModel('seedance', 'seedance-2.5', 'Seedance 2.5'),
  ];
  view.set({
    state: 'ready',
    snapshot_id: 'operator-targets',
    channels: [
      { id: 'local', display_name: '本地', models: localModels },
      { id: 'higgsfield', display_name: 'Higgsfield', models: cloudModels },
    ],
    conflicts: [],
    groups: [
      ...localModels.map(m => ({ id: `local:${m.id}`, entries: [{ channel_id: 'local', entry_id: m.id }] })),
      ...cloudModels.map(m => ({ id: `hf:${m.id}`, entries: [{ channel_id: 'higgsfield', entry_id: m.id }] })),
    ],
  });

  const html = nodes['[data-catalog-results]'].innerHTML;
  const matches = [...html.matchAll(/data-open-operator="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(matches, [
    'video-engine-cluster',
    'video-engine-cluster',
    'video-engine-cluster',
    'video-engine-cluster',
    'video-lipsync',
    'video-minimax-h3-character-swap',
    'video-minimax-h3-motion-transfer',
  ]);

  assert.ok(typeof clickHandler === 'function');
  for (const targetAppId of [
    'video-engine-cluster',
    'video-lipsync',
    'video-minimax-h3-character-swap',
    'video-minimax-h3-motion-transfer',
  ]) {
    let prevented = false;
    let stopped = false;
    clickHandler({
      preventDefault() { prevented = true; },
      stopPropagation() { stopped = true; },
      target: {
        closest(sel) {
          if (sel === '[data-open-operator]') {
            return { getAttribute: () => targetAppId, dataset: { openOperator: targetAppId } };
          }
          return null;
        },
      },
    });
    assert.equal(prevented, true);
    assert.equal(stopped, true);
  }
  assert.deepEqual(JSON.parse(JSON.stringify(calls)), [
    { cap: 'navigation.openApp', payload: { appId: 'video-engine-cluster', path: '/' } },
    { cap: 'navigation.openApp', payload: { appId: 'video-lipsync', path: '/' } },
    { cap: 'navigation.openApp', payload: { appId: 'video-minimax-h3-character-swap', path: '/' } },
    { cap: 'navigation.openApp', payload: { appId: 'video-minimax-h3-motion-transfer', path: '/' } },
  ]);
});

test('empty channels are hidden from results, dropdown, and channel count', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { innerHTML: '', addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const jimengModel = { id: 'sd26', display_name: 'SD2.6', business_type: 'video_generation',
    description: '', identity_review: 'pending', billing_modes: [], upstream_model_id: 'sd26',
    supplier_profiles: [], team_profiles: [] };
  view.set({
    state: 'ready',
    snapshot_id: 'empty-channels',
    channels: [
      { id: 'apimart', display_name: 'apimart', directory_state: 'unavailable', models: [] },
      { id: 'chatgpt', display_name: 'chatgpt', directory_state: 'unavailable', models: [] },
      { id: 'jimeng', display_name: '即梦', directory_state: 'available', models: [jimengModel] },
      { id: 'midjourney', display_name: 'midjourney', directory_state: 'unavailable', models: [] },
      { id: 'empty-avail', display_name: '空可用渠道', directory_state: 'available', models: [] },
    ],
    conflicts: [],
    groups: [{ id: 'sd26', entries: [{ channel_id: 'jimeng', entry_id: 'sd26' }] }],
  });
  const html = nodes['[data-catalog-results]'].innerHTML;
  assert.match(html, /<h2>即梦<\/h2>/);
  assert.doesNotMatch(html, /apimart|chatgpt|midjourney|空可用渠道|渠道目录暂不可用/);
  assert.doesNotMatch(root.innerHTML, /apimart|chatgpt|midjourney|空可用渠道/);
  assert.match(nodes['[data-catalog-count]'].textContent, /1 渠道 \/ 1 张模型卡 \/ 1 条能力/);

  // Empty search result also does not render unavailable channel banners.
  view.filters.query = 'nonexistent-model';
  view.renderResults();
  assert.doesNotMatch(nodes['[data-catalog-results]'].innerHTML, /apimart|chatgpt|midjourney|渠道目录暂不可用/);
});

test('website notice is read-only, permission sensitive and replaced by the real channel', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const base = {state:'ready', snapshot_id:'one', channels:[], groups:[], conflicts:[]};
  const notice = {channel_id:'muse', media:'video', state:'website_only'};
  const results = () => nodes['[data-catalog-results]'].innerHTML;
  view.set({...base, catalog_notices:[notice]});
  assert.match(results(), /Muse Video/);
  assert.doesNotMatch(results(), /data-catalog-card|data-open-operator/);
  assert.match(nodes['[data-catalog-count]'].textContent, /0 渠道 \/ 0 张模型卡 \/ 0 条能力/);
  view.filters.channel = 'muse';
  view.set(base);
  assert.doesNotMatch(results(), /Muse Video/);
  assert.equal(view.filters.channel, 'all');
  view.set({...base, snapshot_id:'two', catalog_notices:[notice], channels:[{id:'muse',models:[
    {id:'real',display_name:'Registered',business_type:'video_generation',billing_modes:[],team_profiles:[],supplier_profiles:[]}
  ]}],groups:[{id:'real',entries:[{channel_id:'muse',entry_id:'real'}]}]});
  assert.match(results(), /Registered/);
  assert.doesNotMatch(results(), /只读说明/);
  for (const id of ['google','google-flow','grok','jimeng','muse']) {
    assert.ok(context.videoChannelBrand(id)?.icon);
    assert.notEqual(context.videoChannelBrand(id).icon,context.videoChannelBrand('local').icon);
  }
  assert.equal(context.videoChannelBrand('unknown'),undefined);
});

test('a network error keeps the last snapshot but revocation clears it and supports recovery', async () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { addEventListener() {}, removeEventListener() {}, querySelectorAll: () => [],
    querySelector: selector => selector === '[data-stale]' ? null : (nodes[selector] ??= {}),
    insertAdjacentHTML: (_, html) => { root.innerHTML = html + root.innerHTML; } };
  const base = {state:'ready', snapshot_id:'one', channels:[], groups:[], conflicts:[],
    catalog_notices:[{channel_id:'muse',media:'video',state:'website_only'}]};
  let failure;
  const view = new context.VideoCatalogView(root, async () => {
    if (failure) throw failure;
    return base;
  });
  await view.load();
  assert.match(root.innerHTML, /data-channel-filter="muse"/);
  failure = {status: 503};
  await view.load();
  assert.ok(view.data);
  assert.match(root.innerHTML, /data-stale/);
  for (const error of [{status:403}, new Error('SESSION_EXPIRED'), new Error('DASHBOARD_DENIED'),
    {status:410, code:'DASHBOARD_SESSION_EXPIRED'}, {code:'UNAUTHENTICATED'},
    new Error('APP_STOPPED'), new Error('INVALID_DASHBOARD_BINDING'), new Error('DASHBOARD_UNSUPPORTED')]) {
    failure = error;
    view.open.add('private-entry');
    await view.load();
    assert.equal(view.data, null);
    assert.equal(view.open.size, 0);
    assert.doesNotMatch(root.innerHTML, /data-channel-filter/);
    failure = null;
    await view.load();
    assert.match(root.innerHTML, /data-channel-filter="muse"/);
  }
});

test('model view keeps personal Muse and APIMart states separate after a grouping correction', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const channel = (id, execution_status) => ({id, display_name:id, models:[
    {id:'shared',display_name:'Same title',business_type:'video_generation',execution_status,
      billing_modes:[],team_profiles:[],supplier_profiles:[]}
  ]});
  const entries = ['apimart','muse'].map(channel_id=>({channel_id,entry_id:'shared'}));
  const data = {state:'ready', snapshot_id:'unchanged', conflicts:[],
    channels:[channel('apimart','ready'),channel('muse','disabled')],
    groups:[{id:'model:same-model',entries}]};
  view.filters.view = 'models';
  view.set(data);
  const before = nodes['[data-catalog-results]'].innerHTML.split('<article').slice(1);
  assert.equal(before.length, 2);
  assert.match(before[0], /APIMart[\s\S]*data-execution-state="ready"/);
  assert.match(before[1], /Muse[\s\S]*data-execution-state="disabled"/);
  assert.doesNotMatch(before[1], /APIMart|data-execution-state="ready"/);
  assert.match(nodes['[data-catalog-count]'].textContent, /2 渠道 \/ 2 张模型卡 \/ 2 条能力/);
  assert.equal(data.groups.length, 1);
  view.set({...data,groups:[
    {id:'model:same-model',entries:[entries[0]]},
    {id:'entry:muse:shared',entries:[entries[1]]}
  ]});
  const html = () => nodes['[data-catalog-results]'].innerHTML;
  assert.match(nodes['[data-catalog-count]'].textContent, /2 渠道 \/ 2 张模型卡 \/ 2 条能力/);
  const cards = html().split('<article').slice(1);
  assert.equal(cards.length, 2);
  assert.match(cards[0], /APIMart[\s\S]*data-execution-state="ready"/);
  assert.match(cards[1], /Muse[\s\S]*data-execution-state="disabled"/);
  view.filters.channel = 'muse';
  view.renderResults();
  assert.doesNotMatch(html(), /APIMart|data-execution-state="ready"/);
  assert.match(html(), /data-execution-state="disabled"/);
  // Channel revocation can arrive before the next grouping snapshot.
  view.set({...data, channels:[data.channels[0]]});
  assert.equal(view.filters.channel, 'all');
  assert.match(html(), /APIMart[\s\S]*data-execution-state="ready"/);
  assert.doesNotMatch(html(), /Muse|data-execution-state="disabled"/);
  assert.match(nodes['[data-catalog-count]'].textContent, /1 渠道 \/ 1 张模型卡 \/ 1 条能力/);
});

test('same snapshot refreshes Muse model status, specifications and removal', () => {
  const context = vm.createContext({ URL });
  vm.runInContext(readFileSync(new URL('../frontend/model-catalog.js', import.meta.url), 'utf8'), context);
  const nodes = {};
  const root = { addEventListener() {}, removeEventListener() {},
    querySelectorAll: () => [], querySelector: selector => nodes[selector] ??= {} };
  const view = new context.VideoCatalogView(root, async () => ({}));
  const model = {id:'clip', display_name:'Original', business_type:'video_generation',
    execution_status:'catalog_only', billing_modes:[],team_profiles:[],supplier_profiles:[]};
  const data = {state:'ready',snapshot_id:'one',conflicts:[],
    groups:[{id:'clip',entries:[{channel_id:'muse',entry_id:'clip'}]}]};
  const update = models => view.set({...data,channels:[{id:'muse',models}]});
  const html = () => nodes['[data-catalog-results]'].innerHTML;
  update([model]);
  view.filters.channel = 'muse';
  update([{...model,display_name:'Updated',execution_status:'disabled'}]);
  assert.match(html(), /Updated/);
  assert.match(html(), /data-execution-state="disabled"/);
  assert.doesNotMatch(html(), /Original/);
  update([]);
  assert.equal(view.filters.channel, 'all');
  assert.doesNotMatch(root.innerHTML, /data-channel-filter="muse"/);
});
