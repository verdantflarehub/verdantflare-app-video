<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { mountCreation } from './creation.js'
import './creation.css'
import WorkActions from './WorkActions.vue'
import ModelCatalog from './ModelCatalog.vue'
import {
  apiRequest,
  extractSubPath,
  extractThemeMode,
  fetchChunkedMediaBlob,
  checkOrderFilm,
  readOrderFilm,
  fetchDashboardData,
  fetchTaskThumbnailBlob,
  getWujieHost,
} from './wujie'

type ReferenceAsset = {
  kind: 'images' | 'videos' | 'audios' | string
  purpose?: string
  artifact_id?: string
  filename?: string
  media_type?: string
  size?: number
  size_bytes?: number
  sha256?: string
  unavailable?: boolean
}

type VideoOrder = {
  can_recover?: boolean
  target_width?: number
  correction?: {artifact_id?:string; width:number; height:number; sha256:string; method:string}
  generation: string; collection: string; integrity: string; validation: string; delivery: string
  measured: {width?: number; height?: number; ratio_error_px?: number; ratio_tolerance_px?: number; sha256?: string}
  expected: {width_at_measured_height?: number; aspect_ratio?: string; resolution?: string}
  quoted_credits?: number; charged_credits?: number; refunded_credits?: number
  events: {kind: string; at: string; rule?: string; validation?: string}[]
}
type Task = {
  order_film?: boolean
  order?: VideoOrder
  order_summary?: {readable_count: number; output_count: number; mismatch_count: number; recovery_count: number}
  video_task_id: string
  project_id: string
  idempotency_key?: string
  title: string
  service: string
  route?: string
  model?: string
  artifact_id?: string | null
  artifact?: { artifact_id?: string; media_type?: string; filename?: string; size?: number; size_bytes?: number; sha256?: string } | null
  references?: ReferenceAsset[]
  reference_limits?: Record<string, number>
  runtime_version?: string | null
  error?: { code?: string; message?: string } | null
  presentation?: { is_generation: boolean; channel_id?: string; model_label?: string; channel_label?: string; channel_icon?: string; generation_code?: string; generation_label?: string }
  gpu_queue?: {
    lease_state?: string | null
    waiting_reason?: string | null
    queue_position?: number | null
    blocking_reason?: string | null
    blocking_holder_id?: string | null
  } | null
  prompt?: string
  status: string
  runtime_stage?: string | null
  created_at: string
  completed_at?: string | null
  duration_seconds?: number | null
  aspect_ratio?: string | null
  title_revision?: number
  content_rating?: string
  media?: { size?: number; width?: number; height?: number; frame_rate?: number | string; frames?: number; duration_seconds?: number; sha256?: string }
  timing?: { total_seconds?: number | null }
  delivery?: { final_artifact_id?: string | null; timing?: { chain_active_seconds?: number | null } } | null
}

type McpStatusPayload = {
  state?: string
  sampled_at?: string | null
  service?: string
  version?: string
  started_at?: string | null
  protocol?: { state?: string; status?: string; sampled_at?: string | null }
  requests?: { count?: number; errors?: number; last_at?: string | null; last_error_at?: string | null }
}

const { isWujie, appSDK, dashboardHost } = getWujieHost()
const base = isWujie ? '' : location.pathname.split('/dashboard')[0]
const tokenKey = `verdantflare.video.dashboard.token:${base}`
const token = ref(isWujie ? '' : (localStorage.getItem(tokenKey) || ''))
const hasAuth = computed(() => isWujie || Boolean(token.value))
const connected = ref(false)
const loading = ref(false)
const loadingMore = ref(false)
const loadMoreError = ref('')
const error = ref('')
type AppTab = 'tasks' | 'studio' | 'models' | 'mcp'
const active = ref<AppTab>('tasks')
const creationRoot = ref<HTMLElement>()
let creator: ReturnType<typeof mountCreation> | undefined
let worksScrollY: number | null = null
watch(active, (tab, previous) => {
  if (tab === 'studio' && previous === 'tasks' && !detailTaskId.value) {
    worksScrollY = dashboardHost?.getScroll?.() ?? window.scrollY
  }
  if (tab === 'studio') creator?.show()
  else creator?.hide()
  if (tab === 'tasks' && !detailTaskId.value) {
    const top = worksScrollY
    worksScrollY = null
    if (top) {
      void nextTick(() => {
        if (active.value !== 'tasks' || detailTaskId.value) return
        if (dashboardHost?.restoreScroll) dashboardHost.restoreScroll(top)
        else window.scrollTo(0, top)
      })
    } else {
      void load(true)
    }
  }
})
const viewMode = ref<'gallery' | 'table'>('gallery')
const tasks = ref<Task[]>([])
const query = ref('')
const status = ref('all')
const lastQueryAt = ref('')
const channel = ref('all')
const project = ref('all')
const channels = ref<{ id: string; label: string }[]>([])
const projects = ref<{ id: string; label: string }[]>([])
const failedIds = ref<string[]>([])
const confirmedFailedIds = ref<string[]>([])
const counts = ref<Record<string, number>>({})
const total = ref(0)
const totalKnown = ref(false)

function acceptWorkTotal(value: unknown) {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) return
  total.value = value
  totalKnown.value = true
}

function resetWorkTotal() {
  total.value = 0
  totalKnown.value = false
}
const page = ref(1)
const rootRef = ref<HTMLElement | null>(null)
const sentinelRef = ref<HTMLElement | null>(null)
const thumbUrls = ref<Record<string, string>>({})
const thumbErrors = ref<Record<string, boolean>>({})
const openMenuId = ref<string | null>(null)
const editError = ref('')
watch([viewMode, active], () => closeMenu())
const pendingDelete = ref<Task | null>(null)
const pendingEdit = ref<Task | null>(null)
const editTitleValue = ref('')
const showCleanupModal = ref(false)
const cleanUnknown = ref(true)
const cleanFailed = ref(false)
const cleanupNotice = ref('')
const actionBusy = ref(false)

const detailTaskId = ref<string | null>(null)
const detailTask = ref<Task | null>(null)
const detailLoading = ref(false)
const detailError = ref('')
const detailCrumb = computed(() => detailTask.value?.title || (detailLoading.value ? '加载中' : detailError.value ? '未找到任务' : '视频任务'))
const detailVideoUrl = ref('')
const wipe = ref(0)
const still = computed(() => {
  const ref = detailTask.value?.references?.find(x => x.kind === 'images' && x.artifact_id && !x.unavailable)
  return ref?.artifact_id ? detailRefUrls.value[ref.artifact_id] : ''
})
const detailVideoLoading = ref(false)
const detailVideoError = ref('')
const detailRefUrls = ref<Record<string, string>>({})
const previewModalImage = ref<{ url: string; title: string } | null>(null)
async function verifySource(file: Blob, expected?: string, size?: number) {
  if (!expected || (size && size !== file.size)) throw Error('原件信息不完整')
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer()))
  if (Array.from(hash, x => x.toString(16).padStart(2, '0')).join('') !== expected)
    throw Error('文件校验失败，请重新读取')
}

const mcpStatus = ref<McpStatusPayload | null>(null)
const mcpLoading = ref(false)

const thumbInFlight = new Set<string>()
let scrollObserver: IntersectionObserver | null = null
let resizeObserver: ResizeObserver | null = null
let pollTimer: ReturnType<typeof setInterval> | null = null
let hostPaused = false
const unsubscribers: Array<() => void> = []

const videoCapabilityCatalog = [
  {
    id: 'artifact',
    title: '素材导入',
    description: '登记项目输入，校验来源与内容哈希。',
    input: '项目 · HTTPS 素材地址 · 文件名 · SHA-256',
    output: 'Artifact 元数据',
    tools: ['artifact.import'],
  },
  {
    id: 'video',
    title: '视频生成',
    description: '参考素材驱动的视频生成，按项目保存任务与结果。',
    input: '提示词 · 图像 / 视频 / 可选音频参考',
    output: '视频任务 · 视频产物',
    tools: ['video.generate', 'video.status', 'video.result', 'video.cancel'],
  },
  {
    id: 'video.regenerate_2k',
    title: 'H3 2K 同源重生成',
    description: '基于已完成 H3 原片在 2K 潜空间网格执行同源音视频重生成（Open-H3-Regenerate-2K-IC），支持串联 RIFE 48 FPS 补帧。',
    input: '项目内已完成 H3 视频 Artifact · 可选提示词 / 网格档位',
    output: '2K 24FPS / 48FPS 音视频产物',
    tools: ['video.regenerate_2k', 'video.status', 'video.result'],
  },
  {
    id: 'video.character_swap',
    title: '角色替换与动作迁移',
    description: '将目标角色身份一致性替换至源视频，或将参考动作迁移至目标角色。',
    input: '源视频 Artifact · 目标角色参考图',
    output: '角色替换 / 动作迁移视频产物',
    tools: ['video.character_swap', 'video.motion_transfer', 'video.motion_transfer.preview'],
  },
  {
    id: 'video.lipsync',
    title: '视频口型同步',
    description: '基于 LatentSync 1.6 对人物视频与驱动干声进行高精度唇形同步。',
    input: '人物源视频 Artifact · 驱动音频 WAV Artifact',
    output: '口型同步视频产物',
    tools: ['video.lipsync', 'video.status', 'video.result'],
  },
  {
    id: 'video.postprocess',
    title: '深度估计与视频插帧',
    description: '将项目 RGB 视频转换为时序深度视频，或使用 RIFE 提升帧率。',
    input: '项目内已登记的视频 Artifact',
    output: '深度视频 / 插帧视频产物',
    tools: ['video.depth.generate', 'video.interpolate.generate'],
  },
]

const labels: Record<string, string> = { queued: '排队中', running: '渲染中', succeeded: '已完成', failed: '失败', cancelled: '已取消' }
const canRemoveTask = (task: Task) => !operatorTask(task.video_task_id) ||
  (task.service === 'tela' && task.video_task_id.startsWith('tela-') && task.status === 'failed')
const operatorTask = (id: string) => /^(vec|vls|hcs|hmt|tela)-/.test(id)
const generation = new Set(['tela', 'h3', 'h3-sol', 'h3-vdn', 'h3-fasth3', 'h3-singularity', 'regenerate_2k', 'character_swap', 'lipsync', 'world_reconstruct', 'fal', 'grok', 'google', 'google-flow', 'higgsfield', 'apimart', 'jimeng'])
const localProcessing = new Set(['h3-latent-upscale', 'sr', 'interpolate', 'depth', 'world_reconstruct'])
const operations: Record<string, string> = { h3: '视频生成', 'h3-sol': '视频生成', 'h3-vdn': '视频生成', 'h3-fasth3': '视频生成', 'h3-singularity': '视频生成', regenerate_2k: '2K 潜空间重生成', character_swap: '视频角色替换', lipsync: '视频口型同步', world_reconstruct: '3D 场景重建（WorldMirror 2.0）', fal: '视频生成', apimart: '视频生成', jimeng: '视频生成', 'h3-latent-upscale': 'H3 潜空间超分', sr: '视频超分', interpolate: '视频补帧', depth: '深度视频' }
const queueReasonLabels: Record<string, string> = {
  human_protected: '视口编辑免杀保护中',
  draining_evictable_peer: '等待空闲热缓存清场释放',
  draining_peer: '等待空闲热缓存清场释放',
  card_committed_saturation: '物理卡承诺预算已满',
  insufficient_vram: '可用显存不足（等待在途任务释放）',
  head_of_line_reservation: '队首独占预约屏障等待中',
  telemetry_stale_fail_closed: '节点遥测过期（安全关闭新准入）',
  node_agent_unhealthy: '节点 GPU 代理未就绪（安全阻断）',
  quarantined_holder_blocking: '前序异常进程隔离冻结中',
  quota_slot_held_by_protected: 'GPU 副本配额被受保护实例占用',
  k8s_slot_exhausted: 'GPU 副本配额已满',
  engine_slot: '等待同引擎执行槽位释放',
  gpu_stage_slot: '等待本地执行槽位释放',
  stage_slot_busy: '本地执行槽位繁忙',
  scheduler_unavailable: 'GPU 调度服务暂不可达',
}
const filtered = computed(() => tasks.value)
const hasMore = computed(() => total.value > 0 && tasks.value.length < total.value && page.value * 24 < total.value)
const modelName = (task: Task) => generation.has(task.service) ? (task.presentation?.model_label || '未记录模型') : (operations[task.service] || '视频处理')
type ChannelBrand = {name:string; icon:string}
const taskBrand = (task: Task) => {
  const lookup = (globalThis as typeof globalThis & {videoChannelBrand: (key?: string) => ChannelBrand | undefined}).videoChannelBrand
  const p = task.presentation
  return lookup(p?.channel_id) || lookup(p?.channel_label) || lookup(task.route) || lookup(task.service)
    || lookup(p?.channel_icon) || (localProcessing.has(task.service) ? lookup('local') : undefined)
}
const routeName = (task: Task) => taskBrand(task)?.name || task.presentation?.channel_label || (localProcessing.has(task.service) ? '本地' : '未记录渠道')
function previewSource(task: Task) {
  const engine = task.service === 'h3-fasth3' ? 'FastH3' : task.service === 'h3-singularity' ? 'Singularity' : ''
  const label = task.presentation?.model_label || modelName(task)
  return [label, routeName(task), engine && !label.includes(engine) && engine].filter(Boolean).join(' · ')
}
const isDrainingQueue = (task: Task) => Boolean(task.status === 'queued' && task.gpu_queue && (task.gpu_queue.lease_state === 'draining' || task.gpu_queue.waiting_reason === 'draining_peer' || task.gpu_queue.blocking_reason === 'draining_evictable_peer'))
const isOriginalOnlyOrder = (task: Task) => Boolean(task.order?.delivery === 'original_only' || task.order?.can_recover)
const orderStage = (value: string) => ({
  passed:'通过', completed:'已完成', stored:'已保存', mismatch:'规格偏差', original_only:'仅原片',
  unavailable:'不可取', validated:'合格可取', expired:'已过期', failed:'失败', pending:'处理中',
  staged:'待入库', unverified:'待核验', running:'进行中', succeeded:'已完成', cancelled:'已取消',
} as Record<string,string>)[value] || '待核对'
const statusLabel = (task: Task) => {
  if (task.order_summary) {
    const s = task.order_summary
    return `${orderStage(task.order?.generation || '')} · 可取 ${s.readable_count}/${s.output_count}` +
      (s.recovery_count ? ' · 取件异常' : s.mismatch_count ? ' · 规格偏差' : '')
  }
  if (task.order?.delivery === 'original_only') return '原片可取 · ' + orderStage(task.order.validation)
  if (task.order?.can_recover) return '待恢复'
  if (task.order?.collection === 'failed') return '取件失败'
  if (task.status === 'running' && task.runtime_stage === 'submission_unknown') {
    return '提交待确认'
  }
  if (task.status === 'queued' && task.gpu_queue) {
    const stage = isDrainingQueue(task) ? '清场衔接中' : '排队中'
    const pos = Number(task.gpu_queue.queue_position)
    return Number.isInteger(pos) && pos > 0 ? `${stage} · #${pos}` : stage
  }
  return labels[task.status] || task.status
}
const queueReasonText = (task: Task) => {
  const gq = task.gpu_queue
  if (!gq || task.status !== 'queued') return ''
  const key = gq.blocking_reason && gq.blocking_reason !== 'none' ? gq.blocking_reason : (gq.waiting_reason || '')
  const baseLabel = queueReasonLabels[key] || (isDrainingQueue(task) ? '等待空闲热缓存清场释放' : '等待可用 GPU 显存准入')
  const rawHolder = typeof gq.blocking_holder_id === 'string' ? gq.blocking_holder_id.trim() : ''
  if (!rawHolder) return baseLabel
  const holderPrefix = rawHolder.split('/')[0]
  const holderMap: Record<string, string> = {
    blender: 'Blender 常驻实例',
    comfyui: 'ComfyUI 常驻实例',
    'video-mcp': '本地视频任务',
    'music-mcp': '本地音乐任务',
    'speech-mcp': '本地语音任务',
    'image-mcp': '本地图像任务',
  }
  return `${baseLabel}（当前占用：${holderMap[holderPrefix] || '前序 GPU 实例'}）`
}
const finalArtifact = (task: Task) => task.artifact?.artifact_id || task.delivery?.final_artifact_id || task.artifact_id || ''
const usesOrderFilm = (task: Task) => task.order_film === true || ['higgsfield', 'google-flow'].includes(task.service)
  || finalArtifact(task).startsWith('vfa1_') || task.artifact_id?.startsWith('vfa1_') === true
const hasResultPreview = (task: Task) => task.status === 'succeeded' && Boolean(task.artifact_id || task.delivery?.final_artifact_id || (usesOrderFilm(task) && task.media?.sha256))
const thumbStatusText = (task: Task) => {
  if (task.order?.delivery === 'original_only') return '原片已保存，可在订单详情下载。校正版单独提供。'
  if (task.order?.collection === 'failed' || task.order?.can_recover) return '尚未取回原片，请在订单详情核对并按原单恢复。'
  if (task.order?.collection === 'expired') return '渠道已确认原片过期'
  if (task.order && task.status === 'failed' && task.order.generation !== 'failed') return '结果待核对，请查看订单详情。'
  if (thumbErrors.value[task.video_task_id]) return '首帧提取失败'
  if (hasResultPreview(task)) return '正在加载首帧…'
  if (task.status === 'succeeded') return '结果视频待取回'
  if (task.status === 'running') return '生成中 · 完成后提取首帧'
  if (task.status === 'queued') return '排队中 · 待生成结果'
  if (task.status === 'failed') return '任务失败 · 无结果视频'
  if (task.status === 'cancelled') return '任务已取消 · 无结果视频'
  return '暂无结果首帧'
}
const taskResolution = (task: Task) => {
  const anyTask = task as Task & { resolution?: string | null }
  if (anyTask.resolution) return anyTask.resolution
  const h = Number(task.media?.height || 0), w = Number(task.media?.width || 0)
  const shortSide = h && w ? Math.min(h, w) : 0
  const longSide = h && w ? Math.max(h, w) : 0
  const route = task.route || task.service
  const h3Services = ['h3', 'h3-sol', 'h3-vdn', 'h3-fasth3', 'h3-singularity']
  const isH3 = h3Services.includes(route) || h3Services.includes(task.service)
  if (shortSide >= 2160) return '4K'
  if (shortSide >= 1408 || longSide >= 2464) return '2K'
  if (shortSide >= 1080) return '1080p'
  if (shortSide >= 760 || (isH3 && shortSide > 0)) return '768p'
  if (shortSide >= 716) return '720p'
  if (shortSide >= 480) return '480p'
  if (task.service === 'regenerate_2k') return '2K'
  if (isH3) return '768p'
  if (route === 'fal' || task.service === 'fal') return '480p'
  if (task.service === 'higgsfield' || task.service === 'grok') return '720p'
  return ''
}
const parseFrameRateNumber = (value?: number | string | null) => {
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) return value
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (/^\d+\/\d+$/.test(trimmed)) {
      const [num, den] = trimmed.split('/').map(Number)
      if (den > 0) return num / den
    }
    const parsed = Number(trimmed)
    if (Number.isFinite(parsed) && parsed > 0) return parsed
  }
  return null
}
const taskFps = (task: Task) => `${Math.round(parseFrameRateNumber(task.media?.frame_rate) ?? 24)}FPS`
const taskDuration = (task: Task) => {
  if (task.duration_seconds != null && Number.isFinite(Number(task.duration_seconds))) return `${task.duration_seconds}S`
  if (task.media?.duration_seconds != null && Number(task.media.duration_seconds) > 0) return `${Math.round(Number(task.media.duration_seconds) * 10) / 10}S`
  const frames = Number(task.media?.frames)
  const fps = parseFrameRateNumber(task.media?.frame_rate)
  if (Number.isFinite(frames) && frames > 0 && fps != null && fps > 0) return `${Math.round((frames / fps) * 10) / 10}S`
  return ''
}
const date = (value?: string | null) => value ? new Date(value).toLocaleString() : '—'
const duration = (task: Task) => {
  const chain = task.delivery?.timing?.chain_active_seconds
  if (chain != null && Number.isFinite(Number(chain)) && Number(chain) > 0) return `${Math.floor(Number(chain))}s`
  return task.timing?.total_seconds != null ? `${Math.floor(task.timing.total_seconds)}s` : '—'
}

function reportHostHeight() {
  if (!isWujie || !dashboardHost?.resize) return
  const el = rootRef.value || document.body
  const h = Math.max(360, Math.ceil(el.getBoundingClientRect().height))
  if (Number.isSafeInteger(h) && h > 0 && h <= 1_000_000) {
    dashboardHost.resize(h)
  }
}

function mergeTasks(existing: Task[], incoming: Task[]) {
  const seen = new Set<string>()
  const out: Task[] = []
  for (const list of [existing, incoming]) {
    for (const item of list) {
      if (!item?.video_task_id || seen.has(item.video_task_id)) continue
      seen.add(item.video_task_id)
      out.push(item)
    }
  }
  return out
}

function revokeDetailMedia() {
  detailVideoLoading.value = false
  previewModalImage.value = null
  if (detailVideoUrl.value) {
    URL.revokeObjectURL(detailVideoUrl.value)
    detailVideoUrl.value = ''
  }
  for (const url of Object.values(detailRefUrls.value)) {
    URL.revokeObjectURL(url)
  }
  detailRefUrls.value = {}
}

function revokeAllThumbnails() {
  for (const url of Object.values(thumbUrls.value)) URL.revokeObjectURL(url)
  thumbUrls.value = {}
  thumbErrors.value = {}
  thumbInFlight.clear()
}

async function fetchThumbnail(task: Task, force = false) {
  const id = task.video_task_id
  if (!hasAuth.value || !hasResultPreview(task) || document.hidden || hostPaused) return
  if (!force && (thumbUrls.value[id] || thumbErrors.value[id] || thumbInFlight.has(id))) return
  if (force) delete thumbErrors.value[id]
  thumbInFlight.add(id)
  try {
    const blob = await fetchTaskThumbnailBlob(id, token.value, base)
    if (!tasks.value.includes(task)) return
    if (thumbUrls.value[id]) URL.revokeObjectURL(thumbUrls.value[id])
    thumbUrls.value[id] = URL.createObjectURL(blob)
    delete thumbErrors.value[id]
  } catch {
    thumbErrors.value[id] = true
  } finally {
    thumbInFlight.delete(id)
  }
}

async function loadThumbnails(list: Task[]) {
  const queue = list.filter((t) => hasResultPreview(t) && !thumbUrls.value[t.video_task_id] && !thumbErrors.value[t.video_task_id])
  let idx = 0
  async function worker() {
    while (idx < queue.length && !document.hidden && !hostPaused) {
      const item = queue[idx++]
      await fetchThumbnail(item)
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, queue.length) }, () => worker()))
}

type DashboardSnapshotResponse = {
  tasks?: Task[]
  channels?: { id: string; label: string }[]
  project_options?: { id: string; label: string }[]
  projects?: string[]
  counts?: Record<string, number>
  cleanable_failed_ids?: string[]
  total?: number
}

let loadRevision = 0
async function load(silent = false) {
  const revision = ++loadRevision
  if (!hasAuth.value || hostPaused) return
  if (!silent) {
    loading.value = true
    loadingMore.value = false
    loadMoreError.value = ''
    error.value = ''
    page.value = 1
  }
  try {
    const data = await fetchDashboardData<DashboardSnapshotResponse>(
      {
        page: 1,
        page_size: 24,
        channel: channel.value,
        project_id: project.value,
        status: status.value,
        q: query.value.trim(),
      },
      token.value,
      base,
    )
    if (revision !== loadRevision) return
    tasks.value = data.tasks || []
    lastQueryAt.value = new Date().toLocaleTimeString()
    channels.value = data.channels || []
    projects.value = data.project_options || (data.projects || []).map((id: string, i: number) => ({ id, label: `未分类 · 历史项目 ${i + 1}（名称不可用）` }))
    counts.value = data.counts || {}
    failedIds.value = data.cleanable_failed_ids || []
    acceptWorkTotal(data.total)
    connected.value = true
    void loadThumbnails(tasks.value)
    await nextTick()
    setupObserver()
    reportHostHeight()
  } catch (cause) {
    if (revision !== loadRevision) return
    if (!silent) {
      connected.value = false
      error.value = cause instanceof Error ? cause.message : '连接失败'
    }
  } finally {
    if (revision === loadRevision && !silent) loading.value = false
  }
}

async function loadMore() {
  if (!hasAuth.value || loading.value || loadingMore.value || !hasMore.value || document.hidden || hostPaused) return
  const revision = loadRevision
  const nextPage = page.value + 1
  loadingMore.value = true
  loadMoreError.value = ''
  try {
    const data = await fetchDashboardData<DashboardSnapshotResponse>(
      {
        page: nextPage,
        page_size: 24,
        channel: channel.value,
        project_id: project.value,
        status: status.value,
        q: query.value.trim(),
      },
      token.value,
      base,
    )
    if (revision !== loadRevision) return
    page.value = nextPage
    acceptWorkTotal(data.total)
    tasks.value = mergeTasks(tasks.value, data.tasks || [])
    void loadThumbnails(data.tasks || [])
    await nextTick()
    if (scrollObserver && sentinelRef.value && hasMore.value) {
      scrollObserver.unobserve(sentinelRef.value)
      scrollObserver.observe(sentinelRef.value)
    }
    reportHostHeight()
  } catch (cause) {
    if (revision !== loadRevision) return
    loadMoreError.value = cause instanceof Error ? cause.message : '加载更多失败'
  } finally {
    if (revision === loadRevision) loadingMore.value = false
  }
}

function setupObserver() {
  if (typeof IntersectionObserver !== 'function' || !sentinelRef.value) return
  scrollObserver?.disconnect()
  scrollObserver = new IntersectionObserver(
    (entries) => {
      if (entries.some((e) => e.isIntersecting) && !loadMoreError.value) {
        void loadMore()
      }
    },
    { root: null, rootMargin: '1800px 0px', threshold: 0 },
  )
  scrollObserver.observe(sentinelRef.value)
}

let detailRevision = 0

async function checkPreview(task: Task, mime: string) {
  if (usesOrderFilm(task)) return checkOrderFilm(task, mime)
  const current = await apiRequest<Task>({
    method:'GET', path:'/api/tasks/'+encodeURIComponent(task.video_task_id), token:token.value, base,
  })
  if (current.video_task_id !== task.video_task_id || current.project_id !== task.project_id ||
      current.status !== 'succeeded' || usesOrderFilm(current) || current.service !== task.service ||
      current.content_rating !== task.content_rating || finalArtifact(current) !== finalArtifact(task) ||
      !task.artifact?.sha256 || current.artifact?.sha256 !== task.artifact.sha256) throw Error()
}

async function downloadOperator() {
  const task = detailTask.value
  const url = detailVideoUrl.value
  const rev = detailRevision
  if (!task || !url || actionBusy.value || hostPaused) return
  actionBusy.value = true
  try {
    await checkPreview(task, 'video/mp4')
    if (hostPaused || rev !== detailRevision || url !== detailVideoUrl.value) return
    const link = document.createElement('a')
    link.href = url
    link.download = task.video_task_id+'.mp4'
    link.click()
  } catch {
    if (rev !== detailRevision) return
    detailRevision++
    revokeDetailMedia()
    detailVideoError.value = '无法确认原件权限或版本，未下载。'
  } finally { actionBusy.value = false }
}

async function loadTaskDetailMedia(task: Task, rev: number) {
  detailVideoError.value = ''
  const finalArtId = finalArtifact(task)
  const isNativeVideo = usesOrderFilm(task) && Boolean(task.media?.sha256)
  if (task.status === 'succeeded' && (finalArtId || isNativeVideo)) {
    detailVideoLoading.value = true
    try {
      const blob = usesOrderFilm(task) ? await readOrderFilm(task)
        : finalArtId && task.service !== 'tela'
        ? await fetchChunkedMediaBlob('artifact', finalArtId, token.value, base, task.artifact?.media_type || 'video/mp4')
        : await fetchChunkedMediaBlob('task', task.video_task_id, token.value, base, 'video/mp4')
      if (operatorTask(task.video_task_id) && !usesOrderFilm(task)) {
        await verifySource(blob, task.artifact?.sha256, task.artifact?.size ?? task.artifact?.size_bytes)
      }
      if (rev !== detailRevision) return
      if (detailVideoUrl.value) URL.revokeObjectURL(detailVideoUrl.value)
      detailVideoUrl.value = URL.createObjectURL(blob)
    } catch (cause) {
      if (rev !== detailRevision) return
      detailVideoError.value = cause instanceof Error ? cause.message : '视频预览加载失败'
    } finally {
      if (rev === detailRevision) detailVideoLoading.value = false
    }
  }

  const refs = task.references || []
  await Promise.all(
    refs.map(async (item) => {
      if (!item.artifact_id || item.unavailable) return
      try {
        const blob = await fetchChunkedMediaBlob('artifact', item.artifact_id, token.value, base, item.media_type || 'application/octet-stream')
        if (operatorTask(task.video_task_id)) await verifySource(blob, item.sha256, item.size ?? item.size_bytes)
        if (rev !== detailRevision) return
        detailRefUrls.value[item.artifact_id] = URL.createObjectURL(blob)
      } catch {
        // Leave individual unavailable reference gracefully empty
      }
    }),
  )
  await nextTick()
  reportHostHeight()
}

async function openTaskById(taskId: string, pushNav = true) {
  if (taskId !== detailTaskId.value) { orderMessage.value = ''; showCorrection.value=false; correctionMethod.value='' }
  const rev = ++detailRevision
  wipe.value = 0
  revokeDetailMedia()
  detailTaskId.value = taskId
  if (hostPaused) return
  detailTask.value = tasks.value.find((t) => t.video_task_id === taskId) || null
  detailLoading.value = true
  detailError.value = ''
  if (pushNav && isWujie) {
    void appSDK?.navigation?.request?.({ target: 'app', path: `/tasks/${encodeURIComponent(taskId)}` })
  }
  try {
    const detail = await apiRequest<Task>({
      method: 'GET',
      path: `/api/tasks/${encodeURIComponent(taskId)}`,
      token: token.value,
      base,
    })
    if (rev !== detailRevision) return
    if (detail.video_task_id !== taskId) throw Error('任务详情不一致')
    detailTask.value = detail
    void loadTaskDetailMedia(detail, rev)
  } catch (cause) {
    if (rev !== detailRevision) return
    detailTask.value = null
    detailError.value = cause instanceof Error ? cause.message : '任务详情读取失败'
  } finally {
    if (rev === detailRevision) {
      detailLoading.value = false
      await nextTick()
      reportHostHeight()
    }
  }
}

function closeTaskDetail(pushNav = true) {
  detailRevision++
  revokeDetailMedia()
  detailTaskId.value = null
  detailTask.value = null
  detailError.value = ''
  if (pushNav && isWujie) {
    void appSDK?.navigation?.request?.({ target: 'app', path: '/tasks' })
  }
  void nextTick(reportHostHeight)
}

const orderMessage = ref('')
const correctionMethod = ref('')
const showCorrection = ref(false)
async function downloadOrder(corrected: boolean) {
  const rev = detailRevision
  const task = detailTask.value
  const digest = corrected ? task?.order?.correction?.sha256 : task?.order?.measured.sha256
  if (!task || !digest || actionBusy.value) return
  actionBusy.value = true
  orderMessage.value = '正在校验所选版本…'
  try {
    let blob: Blob
    const version = corrected ? 'corrected' : 'original'
    const path = `/api/tasks/${encodeURIComponent(task.video_task_id)}/order/read`
    if (corrected && !task.order?.correction?.artifact_id) {
      // Historical corrections have no central version. Never migrate on read.
      const parts: ArrayBuffer[] = []
      let total = 1
      for (let index = 0; index < total; index++) {
        const chunk: {sha256:string; data_b64:string; total_chunks:number; chunk_index:number} = await apiRequest({
          method:'POST',path,body:{version, sha256:digest, index}, token:token.value, base,
        })
        if (rev !== detailRevision || hostPaused) return
        if (chunk.sha256 !== digest || chunk.chunk_index !== index || !Number.isSafeInteger(chunk.total_chunks) ||
            chunk.total_chunks < 1 || chunk.total_chunks > 683 || (index && chunk.total_chunks !== total)) throw Error()
        total = chunk.total_chunks
        parts.push(Uint8Array.from(atob(chunk.data_b64), c => c.charCodeAt(0)).buffer)
        orderMessage.value = `已读取 ${index+1}/${total} 块`
      }
      blob = new Blob(parts,{type:'video/mp4'})
      await verifySource(blob,digest)
    } else {
      const receipt = await apiRequest<{task_id:string; project_id:string; artifact_id:string; sha256:string; size:number}>({
        method:'POST',path,body:{version,sha256:digest},token:token.value,base,
      })
      if (rev !== detailRevision || hostPaused) return
      if (receipt.task_id!==task.video_task_id || receipt.project_id!==task.project_id || receipt.sha256!==digest ||
          (corrected && receipt.artifact_id!==task.order?.correction?.artifact_id)) throw Error()
      blob = await readOrderFilm({video_task_id:task.video_task_id,project_id:task.project_id,
        artifact_id:receipt.artifact_id,media:{sha256:digest,size:receipt.size}}, version)
    }
    if (rev !== detailRevision || hostPaused) return
    const link=document.createElement('a')
    const url=URL.createObjectURL(blob)
    link.href=url
    link.download=corrected?'校正版.mp4':'原片.mp4'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(url),30000)
    orderMessage.value='摘要校验通过，已发起下载'
  } catch {
    if (detailTaskId.value===task.video_task_id) orderMessage.value='所选版本不可读或校验失败，未下载。'
  } finally { actionBusy.value=false }
}

async function actOnOrder(kind: 'recover' | 'revalidate' | 'correct') {
  const taskId = detailTaskId.value
  if (!taskId || actionBusy.value || detailLoading.value) return
  actionBusy.value = true
  orderMessage.value = kind === 'correct' ? '正在制作独立校正版…' : kind === 'recover' ? '正在按原单取件，不重新生成…' : '正在复验已保存的原片…'
  try {
    const order = await apiRequest<VideoOrder>({
      method:'POST', path:`/api/tasks/${encodeURIComponent(taskId)}/order/${kind}`,
      body:{operation_id:crypto.randomUUID().replaceAll('-', ''),
        ...(kind === 'correct' ? {method:correctionMethod.value, source_sha256:detailTask.value?.order?.measured.sha256} : {})}, token:token.value, base,
    })
    if (detailTaskId.value !== taskId) return
    await openTaskById(taskId,false)
    if (detailTaskId.value !== taskId) return
    showCorrection.value=false
    correctionMethod.value=''
    orderMessage.value = kind === 'correct' && order.correction ? '校正版已另存，原片保持不变' : order.collection === 'stored' ? (kind === 'recover' ? '原片已保存' : '复验已记录') :
      order.collection === 'expired' ? '渠道已确认原件过期' : '本次未取回，请核对订单后重试'
    void load(true)
  } catch {
    if (detailTaskId.value === taskId) orderMessage.value = '操作未确认，请刷新查看原单。不会自动重试。'
  } finally {
    actionBusy.value = false
  }
}

async function collectDetailResult() {
  if (!detailTaskId.value || actionBusy.value || hostPaused) return
  const requested = detailRevision
  actionBusy.value = true
  detailError.value = ''
  try {
    const updated = await apiRequest<Task>({
      method: 'POST',
      path: `/api/tasks/${encodeURIComponent(detailTaskId.value)}/result`,
      body: {},
      token: token.value,
      base,
    })
    if (requested !== detailRevision) return
    if (updated.video_task_id !== detailTaskId.value) throw Error('任务结果不一致')
    detailTask.value = updated
    const rev = ++detailRevision
    revokeDetailMedia()
    void loadTaskDetailMedia(updated, rev)
    void load(true)
  } catch (cause) {
    if (requested === detailRevision) detailError.value = cause instanceof Error ? cause.message : '取回结果失败'
  } finally {
    actionBusy.value = false
  }
}

function openReferenceImagePreview(url: string, title: string) {
  previewModalImage.value = { url, title }
}

function openTask(task: Task) {
  if (!isWujie) {
    location.href = `${base}/dashboard/tasks/${encodeURIComponent(task.video_task_id)}`
    return
  }
  void openTaskById(task.video_task_id, true)
}

function selectTab(tab: AppTab, pushNav = true) {
  active.value = tab
  if (tab !== 'tasks' && detailTaskId.value) {
    closeTaskDetail(false)
  } else if (tab === 'tasks' && detailTaskId.value && pushNav) {
    closeTaskDetail(false)
  }
  if (tab === 'mcp') {
    void loadMcpStatus()
  }
  if (pushNav && isWujie) {
    void appSDK?.navigation?.request?.({
      target: 'app',
      path: tab === 'tasks' ? '/tasks' : `/${tab}`,
    })
  }
  void nextTick(reportHostHeight)
}

function applyHostNavigation(raw: unknown) {
  const subPath = extractSubPath(raw)
  const taskMatch = subPath.match(/^\/(?:dashboard\/)?tasks\/([^/]+)$/)
  if (taskMatch?.[1]) {
    active.value = 'tasks'
    const decoded = decodeURIComponent(taskMatch[1])
    if (detailTaskId.value !== decoded) {
      void openTaskById(decoded, false)
    }
    return
  }
  if (subPath === '/studio' && isWujie) {
    selectTab('studio', false)
    return
  }
  if (subPath === '/models' || subPath.startsWith('/models/')) {
    selectTab('models', false)
    return
  }
  if (subPath === '/mcp' || subPath.startsWith('/mcp/')) {
    selectTab('mcp', false)
    return
  }
  if (detailTaskId.value) {
    closeTaskDetail(false)
  }
  active.value = 'tasks'
  void nextTick(reportHostHeight)
}

async function loadMcpStatus() {
  if (!hasAuth.value || mcpLoading.value) return
  mcpLoading.value = true
  try {
    mcpStatus.value = await apiRequest<McpStatusPayload>({
      method: 'GET',
      path: '/api/mcp/status',
      token: token.value,
      base,
    })
    connected.value = true
  } catch {
    // Keep existing status view gracefully
  } finally {
    mcpLoading.value = false
    await nextTick()
    reportHostHeight()
  }
}

function toggleMenu(task: Task) {
  openMenuId.value = openMenuId.value === task.video_task_id ? null : task.video_task_id
}
function closeMenu() {
  openMenuId.value = null
}
async function toggleRating(task: Task) {
  if (actionBusy.value) return
  const id = task.video_task_id
  const mark = task.content_rating !== 'nsfw'
  actionBusy.value = true
  try {
    const result = await apiRequest<{ video_task_id: string; content_rating: string }>({
      method: 'POST', path: '/api/tasks/' + encodeURIComponent(id) + '/content-rating',
      body: { action: mark ? 'mark' : 'clear' }, token: token.value, base,
    })
    if (result.video_task_id !== id || result.content_rating !== (mark ? 'nsfw' : 'general')) {
      throw Error('分级保存结果未确认，请刷新后重试。')
    }
    closeMenu()
    if (thumbUrls.value[id]) URL.revokeObjectURL(thumbUrls.value[id])
    delete thumbUrls.value[id]
    delete thumbErrors.value[id]
    task.content_rating = result.content_rating
    await load()
    cleanupNotice.value = mark ? '已标记为 NSFW，作品按当前内容偏好显示。' : '已切换为 SFW。'
  } catch (cause) {
    closeMenu()
    cleanupNotice.value = cause instanceof Error ? cause.message : '分级保存失败，请重试。'
  } finally {
    actionBusy.value = false
  }
}
function editTaskTitle(task: Task) {
  editError.value = ''
  closeMenu()
  pendingEdit.value = task
  editTitleValue.value = task.title || '视频任务'
}
async function submitEditTitle() {
  const task = pendingEdit.value
  if (!task || actionBusy.value) return
  const current = task.title || '视频任务'
  const trimmed = editTitleValue.value.trim()
  if (!trimmed) {
    editError.value = '请输入作品标题。'
    return
  }
  if (trimmed === current) {
    pendingEdit.value = null
    return
  }
  actionBusy.value = true
  try {
    await apiRequest({
      method: 'POST',
      path: `/api/tasks/${encodeURIComponent(task.video_task_id)}/title`,
      body: { title: trimmed, ...(operatorTask(task.video_task_id) ? { expected_title_revision: task.title_revision } : {}) },
      token: token.value,
      base,
    })
    if (detailTask.value && detailTask.value.video_task_id === task.video_task_id) {
      detailTask.value = { ...detailTask.value, title: trimmed }
    }
    pendingEdit.value = null
    await load()
  } catch (cause) {
    editError.value = cause instanceof Error ? cause.message : '更新名称失败'
  } finally {
    actionBusy.value = false
  }
}
function deleteTask(task: Task) {
  closeMenu()
  if (operatorTask(task.video_task_id) && !['succeeded', 'failed', 'cancelled'].includes(task.status)) {
    cleanupNotice.value = '任务尚未结束，请先取消或等待完成后再删除。'
    return
  }
  pendingDelete.value = task
}
async function confirmDeleteTask() {
  const task = pendingDelete.value
  if (!task || actionBusy.value) return
  actionBusy.value = true
  try {
    await apiRequest({
      method: 'POST',
      path: `/api/tasks/${encodeURIComponent(task.video_task_id)}/delete`,
      body: {},
      token: token.value,
      base,
    })
    pendingDelete.value = null
    tasks.value = tasks.value.filter((t) => t.video_task_id !== task.video_task_id)
    if (detailTaskId.value === task.video_task_id) {
      closeTaskDetail(true)
    }
    await load()
  } catch (cause) {
    pendingDelete.value = null
    cleanupNotice.value = cause instanceof Error ? cause.message : '删除任务失败'
  } finally {
    actionBusy.value = false
  }
}
const cleanableFailedCount = computed(() => showCleanupModal.value ? confirmedFailedIds.value.length : failedIds.value.length)
const retainedFailedCount = computed(() => Math.max(0, (counts.value.failed || 0) - cleanableFailedCount.value))
const canCleanup = computed(() => (counts.value.unknown || 0) > 0 || cleanableFailedCount.value > 0)
const cleanupSelectedCount = computed(() => (cleanUnknown.value ? (counts.value.unknown || 0) : 0) + (cleanFailed.value ? cleanableFailedCount.value : 0))
function openCleanupModal() {
  confirmedFailedIds.value = [...failedIds.value]
  const u = counts.value.unknown || 0
  const f = cleanableFailedCount.value
  cleanUnknown.value = u > 0
  cleanFailed.value = u === 0 && f > 0
  showCleanupModal.value = true
}
async function confirmCleanup() {
  if (actionBusy.value || (!cleanUnknown.value && !cleanFailed.value)) return
  actionBusy.value = true
  try {
    const result = await apiRequest<{
      ok?: boolean
      recovered_count?: number
      cleaned_unknown_count?: number
      cleaned_failed_count?: number
      retained_order_count?: number
      skipped_count?: number
    }>({
      method: 'POST',
      path: '/api/tasks/cleanup',
      body: { clean_unknown: cleanUnknown.value, clean_failed: cleanFailed.value, failed_ids: confirmedFailedIds.value },
      token: token.value,
      base,
    })
    showCleanupModal.value = false
    const parts: string[] = []
    const recovered = Number(result?.recovered_count || 0)
    const cleanedUnknown = Number(result?.cleaned_unknown_count || 0)
    const cleanedFailed = Number(result?.cleaned_failed_count || 0)
    const retained = Number(result?.retained_order_count || 0)
    const otherSkipped = Math.max(0, Number(result?.skipped_count || 0) - retained)
    if (recovered > 0) parts.push(`追回 ${recovered} 项待核对任务`)
    if (cleanedUnknown > 0) parts.push(`清理 ${cleanedUnknown} 项待核对/超时任务`)
    if (cleanedFailed > 0) parts.push(`清理 ${cleanedFailed} 项失败任务`)
    if (retained > 0) parts.push(`保留 ${retained} 项含原片或可恢复的失败订单`)
    if (otherSkipped > 0) parts.push(`跳过 ${otherSkipped} 项未就绪任务`)
    cleanupNotice.value = parts.length ? `清理完成：${parts.join('，')}。` : '无可清理项。'
    await load()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '清理任务失败'
  } finally {
    actionBusy.value = false
  }
}
function saveToken() { localStorage.setItem(tokenKey, token.value); void load() }
function clearToken() { token.value = ''; localStorage.removeItem(tokenKey); connected.value = false; tasks.value = []; revokeAllThumbnails(); closeTaskDetail(false) }
watch(token, resetWorkTotal)
watch([channel, project, query, status], () => {
  tasks.value = []
  resetWorkTotal()
  void load()
})
watch(active, (tab) => { if (tab === 'mcp') void loadMcpStatus(); void nextTick(reportHostHeight) })

onMounted(() => {
  if (isWujie && creationRoot.value) {
    creator = mountCreation(creationRoot.value, {
      backToImage: () => appSDK?.capabilities?.call?.('navigation.openApp',{appId:'image-mcp',path:'/studio'}) ?? Promise.reject(new Error('CAPABILITY_DENIED')),
      call: body => appSDK?.capabilities?.call?.('video.creation',body) ?? Promise.reject(new Error('CAPABILITY_DENIED')),
      preview: async (id, expected) => {
        const task = await apiRequest<Task>({method:'GET',path:'/api/tasks/'+encodeURIComponent(id),token:token.value,base})
        if (task.video_task_id !== id || task.content_rating === 'nsfw' || !hasResultPreview(task)) throw Error('NO_PREVIEW')
        if (expected && (!usesOrderFilm(task) || task.artifact_id !== expected.artifactId ||
            task.media?.sha256 !== expected.sha256)) throw Error('RESULT_MISMATCH')
        const art = task.service === 'tela' ? '' : task.artifact?.artifact_id || task.delivery?.final_artifact_id || task.artifact_id
        return {
          source: previewSource(task),
          authorize: mime => checkPreview(task, mime),
          prompt: task.prompt,
          cover: () => fetchTaskThumbnailBlob(id, token.value, base),
          media: async () => {
            if (usesOrderFilm(task)) return readOrderFilm(task)
            const file = await fetchChunkedMediaBlob(art ? 'artifact' : 'task',art || id,token.value,base,'video/mp4')
            if (id.startsWith('vec-') || task.artifact?.sha256)
              await verifySource(file, task.artifact?.sha256, task.artifact?.size ?? task.artifact?.size_bytes)
            return file
          }
        }
      },
      works: () => selectTab('tasks'),
      detail: id => { selectTab('tasks',false); void openTaskById(id) },
    })
  }
  document.addEventListener('click', closeMenu)
  if (isWujie && appSDK && dashboardHost) {
    document.documentElement.dataset.embedded = 'true'
    document.documentElement.dataset.theme = extractThemeMode(appSDK.theme?.get?.())
    const unsubTheme = appSDK.theme?.subscribe?.((next) => {
      document.documentElement.dataset.theme = extractThemeMode(next)
    })
    if (typeof unsubTheme === 'function') unsubscribers.push(unsubTheme)

    applyHostNavigation(appSDK.navigation?.get?.())
    const unsubNav = appSDK.navigation?.subscribe?.((next) => {
      applyHostNavigation(next)
    })
    if (typeof unsubNav === 'function') unsubscribers.push(unsubNav)

    const unsubPrefs = appSDK.contentPreferences?.subscribe?.(() => {
      if (active.value === 'studio') {
        creator?.hide()
        if (!hostPaused) creator?.show()
      }
      revokeAllThumbnails()
      void load()
      if (detailTaskId.value) void openTaskById(detailTaskId.value, false)
    })
    if (typeof unsubPrefs === 'function') unsubscribers.push(unsubPrefs)

    const unsubLife = appSDK.lifecycle?.subscribe?.((ev) => {
      const state = typeof ev === 'string' ? ev : ev?.state
      if (state === 'hidden' || state === 'dispose') creator?.hide(true)
      if (state === 'active' && active.value === 'studio') creator?.show()
      if (state === 'hidden' || state === 'dispose') {
        hostPaused = true
        detailRevision++
        revokeDetailMedia()
        revokeAllThumbnails()
      } else if (state === 'active') {
        const resume = hostPaused
        hostPaused = false
        if (resume && detailTaskId.value) void openTaskById(detailTaskId.value, false)
        void load(true)
      }
    })
    if (typeof unsubLife === 'function') unsubscribers.push(unsubLife)

    dashboardHost.setDirty?.(false)
    dashboardHost.ready?.()
    if (typeof ResizeObserver === 'function') {
      resizeObserver = new ResizeObserver(() => reportHostHeight())
      if (rootRef.value) resizeObserver.observe(rootRef.value)
      resizeObserver.observe(document.body)
    }
    reportHostHeight()
  }

  void load()
  pollTimer = setInterval(() => {
    if (!document.hidden && !hostPaused && hasAuth.value && active.value === 'tasks' && tasks.value.some((t) => t.status === 'queued' || t.status === 'running')) {
      void load(true)
    }
  }, 6000)
})

onBeforeUnmount(() => {
  detailRevision++
  creator?.hide(true)
  document.removeEventListener('click', closeMenu)
  if (pollTimer) clearInterval(pollTimer)
  for (const unsub of unsubscribers) {
    try { unsub() } catch { /* ignore */ }
  }
  resizeObserver?.disconnect()
  scrollObserver?.disconnect()
  revokeAllThumbnails()
  revokeDetailMedia()
})
</script>

<template>
  <div ref="rootRef" class="video-app-shell" :class="{ 'is-creating': isWujie && active === 'studio' }">
    <header v-if="!isWujie" class="site-header"><div class="nav"><a class="brand" href="#"><span class="brand-mark" /><span>VerdantFlare</span><span class="brand-tag">VIDEO MCP</span></a><div class="nav-actions"><span class="pill-badge">{{ connected ? '已连接' : '等待连接' }}</span><button class="button" @click="token ? clearToken() : undefined">{{ token ? '清除 Token' : '未配置 Token' }}</button></div></div></header>
    <div class="workspace">
      <div v-if="isWujie && detailTaskId" class="video-detail-heading">
        <nav aria-label="面包屑" class="video-crumbs">
          <button type="button" @click="closeTaskDetail()">Video MCP</button>
          <span aria-hidden="true">/</span>
          <button type="button" @click="closeTaskDetail()">任务</button>
          <span aria-hidden="true">/</span>
          <span aria-current="page" :title="detailCrumb">{{ detailCrumb }}</span>
        </nav>
        <h1>Video MCP</h1>
        <p>视频任务、模型与 MCP 服务工作台</p>
      </div>
      <header v-else-if="isWujie" class="media-head" :class="{ creating: active === 'studio' }">
        <div class="media-brand"><strong>Video MCP</strong><small>视频生成与编辑</small></div>
        <nav class="wujie-tab-bar media-tabs" role="tablist" aria-label="业务页签">
          <button v-for="item in ([['tasks','我的作品'],['models','模型'],['mcp','MCP']] as const)" :key="item[0]" type="button" role="tab" class="wujie-tab-btn media-tab" :class="{ active: active === item[0] }" :aria-selected="active === item[0] ? 'true' : 'false'" @click="selectTab(item[0])">{{ item[1] }}<span v-if="item[0] === 'tasks'" class="work-count">{{ hasAuth && totalKnown ? total : '\u2014' }}</span></button>
        </nav>
      </header>
      <aside v-else class="workspace-nav" aria-label="业务导航"><p>WORKSPACE</p><button v-for="item in ([['tasks','01 / TASKS'],['models','02 / MODELS'],['mcp','03 / MCP']] as const)" :key="item[0]" class="nav-link" :class="{ selected: active === item[0] }" @click="selectTab(item[0])">{{ item[1] }}</button></aside>
      <main class="market-page">
        <div v-if="isWujie" v-show="active === 'studio'" ref="creationRoot"></div>
        <section v-if="!hasAuth" class="market-wrap business-section"><h1>连接 Video MCP</h1><p class="business-muted">使用工作区 Token 读取真实任务、模型和服务状态。</p><form class="token-form" @submit.prevent="saveToken"><input data-testid="token-input" v-model="token" type="password" autocomplete="off" placeholder="Video MCP Token" required /><button data-testid="connect-token" class="button primary">连接</button></form></section>

        <section v-else-if="active === 'tasks' && detailTaskId" data-testid="task-detail-view" class="market-wrap business-section detail-panel">
          <div v-if="detailTask && canRemoveTask(detailTask)" class="detail-top-actions">
            <button v-if="!operatorTask(detailTask.video_task_id)" type="button" class="button" @click="editTaskTitle(detailTask)">编辑名称</button>
            <button v-if="!detailTask.order && (detailTask.status === 'running' || detailTask.status === 'queued' || (detailTask.status === 'succeeded' && !detailVideoUrl && !detailVideoLoading))" type="button" class="button" :disabled="actionBusy" @click="collectDetailResult">同步 / 取回结果</button>
            <button type="button" class="button danger" @click="deleteTask(detailTask)">删除</button>
          </div>

          <p v-if="detailLoading && !detailTask" class="empty">正在读取任务详情…</p>
          <p v-else-if="detailError && !detailTask" class="empty">{{ detailError }}</p>
          <template v-else-if="detailTask">
            <div class="detail-header-card business-card">
              <div class="detail-title-line">
                <h2>{{ detailTask.title || '视频任务' }}</h2>
                <div class="detail-badges">
                  <span v-if="detailTask.content_rating === 'nsfw'" class="badge-tag badge-nsfw" title="受限制内容">NSFW</span>
                  <span class="badge-status" :class="[detailTask.status, { draining: isDrainingQueue(detailTask) }]">{{ statusLabel(detailTask) }}</span>
                </div>
              </div>
              <p class="business-muted">
                <span>模型：{{ modelName(detailTask) }} × <i v-if="taskBrand(detailTask)" class="channel-logo" aria-hidden="true" v-html="taskBrand(detailTask)?.icon" /> {{ routeName(detailTask) }}</span>
                <span v-if="taskResolution(detailTask)"> · {{ taskResolution(detailTask) }}</span>
                <span v-if="detailTask.aspect_ratio"> · {{ detailTask.aspect_ratio }}</span>
                <span v-if="taskDuration(detailTask)"> · {{ taskDuration(detailTask) }}</span>
                <span> · 创建于 {{ date(detailTask.created_at) }}</span>
                <span> · 耗时 {{ duration(detailTask) }}</span>
              </p>
              <p v-if="queueReasonText(detailTask)" class="card-queue-reason">阻塞原因：{{ queueReasonText(detailTask) }}</p>
              <details class="business-muted"><summary>技术详情</summary>
                任务 ID <code>{{ detailTask.video_task_id }}</code> · 项目 <code>{{ detailTask.project_id }}</code>
              </details>
              <section v-if="detailTask.order" class="order-facts">
                <h3>订单详情</h3>
                <div v-if="detailTask.order.can_recover">
                  <button class="button" :disabled="actionBusy || detailLoading" @click="actOnOrder('recover')">按原单恢复</button>
                  仅取回已有成果，不重新生成
                </div>
                <div class="order-actions" v-if="detailTask.order.delivery !== 'unavailable' && detailTask.order.measured.sha256">
                  <button class="button" :disabled="actionBusy" @click="downloadOrder(false)">下载原片</button>
                  <button class="button" :disabled="actionBusy" @click="actOnOrder('revalidate')">复验原片</button>
                  <button v-if="detailTask.order.target_width" class="button" :disabled="actionBusy" @click="showCorrection=true">制作校正版</button>
                  <fieldset v-if="showCorrection && detailTask.order.target_width">
                    <legend>另存为 {{ detailTask.order.target_width }} × {{ detailTask.order.measured.height }} · 本地处理 0 积分</legend>
                    <label><input v-model="correctionMethod" type="radio" value="pad">两侧补黑边，保留完整画面</label>
                    <label><input v-model="correctionMethod" type="radio" value="stretch">横向拉伸，画面比例会改变</label>
                    <button class="button" :disabled="actionBusy || !correctionMethod" @click="actOnOrder('correct')">确认制作</button>
                    <button class="button" :disabled="actionBusy" @click="showCorrection=false; correctionMethod=''">取消</button>
                  </fieldset>
                  <p v-if="detailTask.order.correction">校正版 · {{ detailTask.order.correction.method==='pad'?'补边':'拉伸' }} · {{ detailTask.order.correction.width }} × {{ detailTask.order.correction.height }} · 已验收
                    <button class="button" :disabled="actionBusy" @click="downloadOrder(true)">下载校正版</button>
                  </p>
                </div>
                <p v-if="orderMessage" role="status">{{ orderMessage }}</p>
                <p class="order-steps">生成 {{ orderStage(detailTask.order.generation) }} · 取件 {{ orderStage(detailTask.order.collection) }} · 完整性 {{ orderStage(detailTask.order.integrity) }}</p>
                <p class="order-verdict">验收 {{ orderStage(detailTask.order.validation) }} · 交付 {{ orderStage(detailTask.order.delivery) }}</p>
                <p class="order-measure">目标 {{ detailTask.order.expected.resolution || taskResolution(detailTask) || '' }} {{ detailTask.order.expected.aspect_ratio }}
                  <span v-if="detailTask.order.expected.width_at_measured_height">（按实测高度应宽 {{ detailTask.order.expected.width_at_measured_height }} px）</span>
                  · 实测 {{ detailTask.order.measured.width ?? '—' }} × {{ detailTask.order.measured.height ?? '—' }}
                  · 宽度偏差 {{ detailTask.order.measured.ratio_error_px ?? '未知' }} px · 容差 {{ detailTask.order.measured.ratio_tolerance_px ?? (detailTask.service==='higgsfield' && detailTask.model!=='grok_video_v15_lite' ? 2 : '未知') }} px</p>
                <p class="order-credits">积分 · 报价 {{ detailTask.order.quoted_credits ?? '未知' }} · 实扣 {{ detailTask.order.charged_credits ?? '未知' }} · 退款 {{ detailTask.order.refunded_credits ?? '未知' }}</p>
                <details v-if="detailTask.order.events.length"><summary>阶段与验收历史</summary>
                  <p v-for="(e,i) in detailTask.order.events" :key="i">{{ date(e.at) }} · {{ e.rule || e.kind }} {{ e.validation ? orderStage(e.validation) : '' }}</p>
                </details>
              </section>
              <p v-if="(!detailTask.order || detailTask.order.generation==='failed') && detailTask.error?.message" class="detail-error-banner">执行错误：{{ detailTask.error.message }}</p>
              <p v-if="detailError" class="detail-error-banner">{{ detailError }}</p>
            </div>

            <div class="detail-grid">
              <div class="business-card detail-media-card">
                <h3>成片预览</h3>
                <div v-if="detailVideoUrl" class="detail-video-box cr-screen">
                  <video :src="detailVideoUrl" controls controlslist="nodownload" playsinline preload="metadata" class="detail-video-player" />
                  <img v-if="still && wipe" :src="still" alt="原始参考图" :style="{clipPath:'inset(0 '+(100-wipe)+'% 0 0)'}">
                </div>
                <p v-else-if="detailVideoLoading" class="empty">正在加载成片媒体流…</p>
                <p v-else-if="detailVideoError" class="empty">{{ detailVideoError }} <button type="button" class="button" v-if="!detailTask.order" @click="operatorTask(detailTask.video_task_id) ? openTaskById(detailTask.video_task_id,false) : collectDetailResult()">重试取回</button></p>
                <p v-else class="empty">{{ thumbStatusText(detailTask) }}</p>
                <div class="cr-row cr-view-tools" v-if="detailVideoUrl && operatorTask(detailTask.video_task_id)">
                  <label v-if="still">原图对比 <input type="range" min="0" max="100" v-model.number="wipe" /></label>
                  <button v-if="wipe" class="button" @click="wipe=0">仅看成片</button>
                  <button class="button" type="button" :disabled="actionBusy" @click="downloadOperator">下载原件</button>
                </div>
              </div>

              <div class="business-card detail-meta-card">
                <h3>提示词与输入参考</h3>
                <div class="detail-prompt-box">{{ detailTask.prompt || operations[detailTask.service] || '未传入提示词' }}</div>
                <div v-if="detailTask.references?.length" class="detail-refs-list">
                  <div v-for="(refItem, idx) in detailTask.references" :key="`${refItem.artifact_id || idx}`" class="detail-ref-item">
                    <div class="detail-ref-head">
                      <strong>{{ refItem.purpose || refItem.filename || refItem.kind }}</strong>
                      <span class="business-muted">{{ refItem.kind }}</span>
                    </div>
                    <p v-if="refItem.unavailable" class="business-muted">素材不可用</p>
                    <template v-else-if="refItem.artifact_id && detailRefUrls[refItem.artifact_id]">
                      <button v-if="refItem.kind === 'images'" type="button" class="detail-ref-img-btn" @click="openReferenceImagePreview(detailRefUrls[refItem.artifact_id], refItem.purpose || refItem.filename || '参考图')">
                        <img :src="detailRefUrls[refItem.artifact_id]" :alt="refItem.purpose || '参考图'" />
                      </button>
                      <video v-else-if="refItem.kind === 'videos'" :src="detailRefUrls[refItem.artifact_id]" controls playsinline preload="metadata" class="detail-ref-video" />
                      <audio v-else :src="detailRefUrls[refItem.artifact_id]" controls preload="metadata" class="detail-ref-audio" />
                    </template>
                    <p v-else class="business-muted">正在读取参考素材…</p>
                  </div>
                </div>
                <p v-else class="business-muted">无关联参考附件。</p>
              </div>
            </div>
          </template>
        </section>

        <section v-else-if="active === 'tasks'" data-testid="tasks-view" :class="{ 'media-works': isWujie }" class="market-wrap business-section">
          <h1 v-if="!isWujie">任务</h1>
          <p v-if="!isWujie" class="business-muted">视频生成与处理任务 · {{ total }} 条</p>
          <div class="market-toolbar">
            <label class="market-search"><span>任务 / 项目 / Prompt</span><input data-testid="task-search" v-model="query" type="search" placeholder="搜索任务编号、提示词或项目…" /></label>
            <label><span>渠道</span><select data-testid="channel-filter" v-model="channel"><option value="all">全部渠道</option><option v-for="item in channels" :key="item.id" :value="item.id">{{ item.label }}</option></select></label>
            <label><span>所属项目</span><select data-testid="project-filter" v-model="project"><option value="all">全部项目</option><option v-for="item in projects" :key="item.id" :value="item.id">{{ item.label }}</option></select></label>
            <div class="toolbar-right-actions">
              <div class="view-mode-switch" role="group" aria-label="视图切换">
                <button type="button" class="button" :class="{ primary: viewMode === 'gallery' }" @click="viewMode = 'gallery'">画廊</button>
                <button type="button" class="button" :class="{ primary: viewMode === 'table' }" @click="viewMode = 'table'">表格</button>
              </div>
              <button type="button" class="button" :class="{ 'amber-cleanup': (counts.unknown || 0) > 0 }" :disabled="!canCleanup" @click="openCleanupModal">清理</button>
              <button v-if="isWujie" type="button" class="button" @click="load()">刷新</button>
              <button v-if="isWujie" type="button" class="media-new" @click="creator?.start($event.currentTarget as HTMLElement, () => selectTab('studio'))">＋ 创建视频</button>
            </div>
          </div>
          <div class="work-pills">
          <div class="market-filter-row" aria-label="订单视图">
            <button v-for="item in [['orders','生成订单'],['order_failed','取件异常'],['order_mismatch','规格偏差']]" :key="item[0]" :class="{active:status===item[0]}" @click="status=item[0]">{{ item[1] }}</button>
          </div>
          <div class="market-filter-row"><button v-for="item in [['all','全部状态'],['queued','⏳ 排队中'],['running','⚡ 渲染中'],['unknown','⚠ 待核对'],['succeeded','✓ 已完成'],['failed','✕ 失败'],['cancelled','已取消']]" :key="item[0]" :class="{ active: status === item[0], 'amber-chip': item[0] === 'unknown' && (counts.unknown || 0) > 0 }" @click="status = item[0]">{{ item[1] }} <span v-if="item[0] !== 'all'">{{ counts[item[0]] || 0 }}</span></button></div>
          </div>
          <div v-if="cleanupNotice" class="cleanup-notice-banner" role="status"><span>{{ cleanupNotice }}</span><button type="button" class="button" @click="cleanupNotice = ''">关闭</button></div>
          <p v-if="loading" class="empty">正在读取任务…</p>
          <p v-else-if="error" class="empty">{{ error }} <span v-if="lastQueryAt">上次更新 {{ lastQueryAt }}</span> <button class="button" @click="load()">重试</button></p>
          <p v-else-if="!filtered.length" class="empty">暂无匹配记录，请清除筛选后重试。</p>
          <div v-else-if="viewMode === 'gallery'" class="model-results grid"><article v-for="task in filtered" :key="task.video_task_id" data-testid="task-card" class="model-card" :class="{ 'menu-open': openMenuId === task.video_task_id }" role="link" tabindex="0" :aria-label="`查看 ${task.title || '视频任务'}`" @click="openTask(task)" @keydown.enter.self="openTask(task)"><div class="card-thumb-wrap"><img v-if="thumbUrls[task.video_task_id]" :src="thumbUrls[task.video_task_id]" alt="生成视频首帧" class="card-thumb-img" /><span v-else class="thumb-placeholder" :class="{ 'thumb-error': thumbErrors[task.video_task_id] }"><span>{{ thumbStatusText(task) }}</span><button v-if="thumbErrors[task.video_task_id]" type="button" class="button thumb-retry-btn" @click.stop="fetchThumbnail(task, true)">重试首帧</button></span><div class="task-identity generation-identity" :title="`${modelName(task)} × ${routeName(task)}`"><strong class="identity-model">{{ modelName(task) }}</strong><span class="identity-separator" aria-hidden="true">×</span><strong class="identity-channel"><i v-if="taskBrand(task)" class="channel-logo" aria-hidden="true" v-html="taskBrand(task)?.icon" />{{ routeName(task) }}</strong></div><span class="card-badges"><span v-if="task.content_rating === 'nsfw'" class="badge-tag badge-nsfw" data-rating="nsfw" title="受限制内容">NSFW</span><span class="badge-status" :class="[task.status, { draining: isDrainingQueue(task), 'original-only': isOriginalOnlyOrder(task) }]">{{ statusLabel(task) }}</span></span><div class="card-times"><span>{{ date(task.created_at) }}</span><span>总耗时 {{ duration(task) }}</span></div></div><div class="card-body"><div><div class="card-title-row">{{ task.title || '视频任务' }}</div><p class="card-prompt">{{ task.service === 'world_reconstruct' ? (task.prompt || operations[task.service]) : (generation.has(task.service) ? (task.prompt || '未提供提示词') : operations[task.service] || '视频处理') }}</p><p v-if="queueReasonText(task)" class="card-queue-reason" data-testid="card-queue-reason">阻塞原因：{{ queueReasonText(task) }}</p></div><div class="card-footer"><div class="model-tags"><span v-if="task.presentation?.generation_code" class="generation-type" tabindex="0" :title="task.presentation.generation_label" :data-tooltip="task.presentation.generation_label" :aria-label="`${task.presentation.generation_code} · ${task.presentation.generation_label}`">{{ task.presentation.generation_code }}</span><span v-if="generation.has(task.service) && taskResolution(task)">{{ taskResolution(task) }}</span><span v-if="generation.has(task.service) && task.aspect_ratio">{{ task.aspect_ratio }}</span><span v-if="taskDuration(task)">{{ taskDuration(task) }}</span><span v-if="generation.has(task.service)">{{ taskFps(task) }}</span></div>
              <WorkActions :id="task.video_task_id" :open="openMenuId === task.video_task_id"
                :rated="task.content_rating === 'nsfw'" :busy="actionBusy"
                @toggle="toggleMenu(task)" @close="closeMenu" @edit="editTaskTitle(task)"
                @rating="toggleRating(task)" @delete="deleteTask(task)" />
            </div></div></article></div>
          <div v-else class="task-table-wrap">
            <table class="task-table">
              <thead>
                <tr>
                  <th>预览</th>
                  <th>任务 / 提示词</th>
                  <th>模型 × 渠道</th>
                  <th>规格</th>
                  <th>状态</th>
                  <th>创建时间 / 耗时</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="task in filtered" :key="task.video_task_id" data-testid="task-row" @click="openTask(task)">
                  <td class="table-thumb-cell">
                    <img v-if="thumbUrls[task.video_task_id]" :src="thumbUrls[task.video_task_id]" alt="首帧" class="table-thumb-img" />
                    <span v-else class="table-thumb-empty">{{ task.status === 'succeeded' ? '待提取' : '—' }}</span>
                  </td>
                  <td>
                    <div class="table-title">{{ task.title || '视频任务' }} <span v-if="task.content_rating === 'nsfw'" class="badge-tag badge-nsfw" title="受限制内容">NSFW</span></div>
                    <div class="table-sub">{{ task.prompt || operations[task.service] || '—' }}</div>
                    <div v-if="queueReasonText(task)" class="card-queue-reason">{{ queueReasonText(task) }}</div>
                  </td>
                  <td>{{ modelName(task) }} × <i v-if="taskBrand(task)" class="channel-logo" aria-hidden="true" v-html="taskBrand(task)?.icon" /> {{ routeName(task) }}</td>
                  <td>{{ [taskResolution(task), task.aspect_ratio, taskDuration(task)].filter(Boolean).join(' · ') || '—' }}</td>
                  <td><span class="badge-status" :class="[task.status, { draining: isDrainingQueue(task), 'original-only': isOriginalOnlyOrder(task) }]">{{ statusLabel(task) }}</span></td>
                  <td>
                    <div>{{ date(task.created_at) }}</div>
                    <div class="business-muted">耗时 {{ duration(task) }}</div>
                  </td>
                  <td @click.stop>

              <WorkActions :id="task.video_task_id" :open="openMenuId === task.video_task_id"
                :rated="task.content_rating === 'nsfw'" :busy="actionBusy"
                @toggle="toggleMenu(task)" @close="closeMenu" @edit="editTaskTitle(task)"
                @rating="toggleRating(task)" @delete="deleteTask(task)" />
            </td>
                </tr>
              </tbody>
            </table>
          </div>
          <div ref="sentinelRef" class="market-filter-row"><span v-if="loadingMore">正在加载更多任务…（已加载 {{ filtered.length }} / 共 {{ total }} 条）</span><template v-else-if="loadMoreError"><span>加载更多失败：{{ loadMoreError }}（已保留 {{ filtered.length }} / 共 {{ total }} 条）</span><button class="button" @click="loadMore">重试加载</button></template><template v-else-if="hasMore"><span>已加载 {{ filtered.length }} / 共 {{ total }} 条</span><button class="button" @click="loadMore">加载更多</button></template><span v-else-if="total > 0">已加载全部 {{ total }} 条任务</span></div>
        </section>

        <section v-else-if="active === 'models'" data-testid="models-view" class="market-wrap business-section"><h1>模型服务</h1><ModelCatalog :token="token" :base="base" /></section>

        <section v-else-if="active === 'mcp'" data-testid="mcp-view" class="market-wrap business-section">
          <h1>MCP 服务</h1>
          <p class="business-muted">连接状态：{{ connected ? '已连接' : '未知' }}<span v-if="mcpStatus?.version"> · 版本 {{ mcpStatus.version }}</span></p>
          <div class="mcp-status-grid">
            <div class="business-card">
              <h3>Video MCP Server</h3>
              <p class="business-muted">任务接入、多渠道编排、Artifact 与服务协议状态</p>
              <dl class="mcp-kv">
                <dt>协议健康检查</dt>
                <dd>{{ mcpStatus?.protocol?.state === 'fresh' ? (mcpStatus.protocol?.status === 'ready' ? '通过' : '待连接') : '就绪' }}</dd>
                <dt>最近采样时间</dt>
                <dd>{{ date(mcpStatus?.protocol?.sampled_at || mcpStatus?.sampled_at) }}</dd>
                <dt>累计处理请求</dt>
                <dd>{{ mcpStatus?.requests?.count ?? 0 }} 次（错误 {{ mcpStatus?.requests?.errors ?? 0 }} 次）</dd>
              </dl>
            </div>
          </div>
          <h2 class="mcp-subheading">MCP 工具与能力契约</h2>
          <div class="business-models">
            <article v-for="cap in videoCapabilityCatalog" :key="cap.id" class="business-card catalog-card">
              <h3>{{ cap.title }}</h3>
              <p class="model-desc">{{ cap.description }}</p>
              <dl class="model-params">
                <dt>输入</dt><dd>{{ cap.input }}</dd>
                <dt>输出</dt><dd>{{ cap.output }}</dd>
              </dl>
              <div class="model-cap-row">
                <span v-for="toolName in cap.tools" :key="toolName" class="cap-pill"><strong>MCP</strong> {{ toolName }}</span>
              </div>
            </article>
          </div>
        </section>

        <div v-if="pendingDelete" class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal-window modal-window-sm"><div class="modal-head"><strong>删除任务</strong><button type="button" class="button" @click="pendingDelete = null">关闭</button></div><div class="dialog-body"><p>确认删除任务「{{ pendingDelete.title || pendingDelete.video_task_id }}」吗？{{ pendingDelete.service === 'tela' ? '仅从 Video MCP 和 Tela 列表移除，保留素材和历史关联。' : '此操作不可恢复。' }}</p><div class="actions"><button type="button" class="button" @click="pendingDelete = null">取消</button><button type="button" class="button danger" :disabled="actionBusy" @click="confirmDeleteTask">{{ actionBusy ? '删除中…' : '确认删除' }}</button></div></div></div></div>
        <div v-if="pendingEdit" class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal-window modal-window-sm"><div class="modal-head"><strong>编辑任务名称</strong><button type="button" class="button" @click="pendingEdit = null">关闭</button></div><form class="dialog-body" @submit.prevent="submitEditTitle"><p v-if="editError" role="alert">{{ editError }}</p><div class="form-grid"><label class="full">任务名称（1–64 字）<input v-model="editTitleValue" maxlength="64" required /></label></div><div class="actions"><button type="button" class="button" @click="pendingEdit = null">取消</button><button type="submit" class="button primary" :disabled="actionBusy">{{ actionBusy ? '保存中…' : '保存名称' }}</button></div></form></div></div>
        <div v-if="showCleanupModal" class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal-window modal-window-sm"><div class="modal-head"><strong>清理任务</strong><button type="button" class="button" @click="showCleanupModal = false">关闭</button></div><div class="dialog-body"><p class="cleanup-dialog-desc">请选择需要批量统一清理的任务类别：</p><div class="cleanup-options"><label class="cleanup-check-card" :class="{ 'checked-amber': cleanUnknown }"><input v-model="cleanUnknown" type="checkbox" /><div class="cleanup-check-body"><div class="cleanup-check-top"><span class="cleanup-check-title">待核对 / 超时任务 <span class="cleanup-default-pill">默认勾选</span></span><span class="cleanup-count-badge amber">{{ counts.unknown || 0 }} 项</span></div><div class="cleanup-check-sub">先向渠道核对结果：若实际已成片则自动追回为「已完成」；若仍卡死、超时或连接断开，直接清理移除。</div></div></label><label class="cleanup-check-card" :class="{ 'checked-danger': cleanFailed }"><input v-model="cleanFailed" type="checkbox" /><div class="cleanup-check-body"><div class="cleanup-check-top"><span class="cleanup-check-title">已失败任务</span><span class="cleanup-count-badge danger">{{ cleanableFailedCount }} 项</span></div><div class="cleanup-check-sub">移除当前筛选范围内无结果的失败记录。Tela 任务将从两个工作台同步移除，保留素材。<template v-if="retainedFailedCount > 0">另有 {{ retainedFailedCount }} 项含原片或可恢复的失败订单受保护，不会被清理。</template></div></div></label></div><div class="cleanup-dialog-foot"><span class="cleanup-dialog-hint">共 {{ cleanupSelectedCount }} 项待清理</span><div class="actions"><button type="button" class="button" @click="showCleanupModal = false">取消</button><button type="button" class="button primary" :disabled="actionBusy || cleanupSelectedCount === 0" @click="confirmCleanup">{{ actionBusy ? '清理中…' : '确认清理' }}</button></div></div></div></div></div>
        <div v-if="previewModalImage" class="modal-backdrop" role="dialog" aria-modal="true" @click.self="previewModalImage = null"><div class="modal-window"><div class="modal-head"><strong>{{ previewModalImage.title }}</strong><button type="button" class="button" @click="previewModalImage = null">关闭</button></div><div class="dialog-body preview-img-dialog"><img :src="previewModalImage.url" :alt="previewModalImage.title" /></div></div></div>
      </main>
    </div>
  </div>
</template>

<style scoped>
.media-head .media-brand strong {font-size:19px}
.order-facts {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 20px;margin-top:16px;padding-top:16px;border-top:1px solid #8796a538;font-size:14px;line-height:1.6}
.order-facts>* {grid-column:1/-1;margin:0;overflow-wrap:anywhere}
.order-facts h3 {font-size:16px;order:-4}
.order-facts .order-steps,.order-facts .order-verdict {grid-column:auto;order:-3;padding:12px 14px;background:#8796a514;border-radius:10px}
.order-facts .order-measure {order:-2}
.order-facts .order-credits {order:-1;opacity:.8}
.order-facts .order-actions,.order-facts fieldset {display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.order-facts fieldset,.order-actions p {width:100%;box-sizing:border-box;margin:0;padding:12px;border:1px solid #8796a54d;border-radius:10px}
.order-facts fieldset label,.order-facts summary {cursor:pointer}
.order-actions p button {margin-inline-start:12px}
@media(max-width:760px){.order-facts {grid-template-columns:1fr}}

.token-form { display:flex; gap:12px; max-width:560px; margin-top:24px }
.token-form input { flex:1; min-width:0; border:1px solid var(--line); border-radius:8px; padding:10px 12px; background:var(--subtle); color:var(--ink) }
.video-detail-heading { margin-bottom:16px }
.video-detail-heading h1 { margin:6px 0 0; font-size:24px; line-height:1.35 }
.video-detail-heading p { margin:4px 0 0; font-size:13px; color:var(--muted) }
.video-crumbs { display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 8px; font-size:13px; color:var(--muted) }
.video-crumbs button { padding:0; background:none; border:0; font:inherit; color:inherit; cursor:pointer }
.video-crumbs button:hover, .video-crumbs button:focus-visible { color:var(--green); text-decoration:underline }
.video-crumbs [aria-current] { color:var(--paper); overflow-wrap:anywhere; min-width:0 }
.media-head {display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px 14px;min-height:42px;border-bottom:1px solid var(--line,#29322f);padding:0 0 5px;margin:0 0 9px}
.media-brand {display:flex;align-items:baseline;gap:12px;white-space:nowrap}
.media-brand strong {font-size:16px;letter-spacing:-.35px;font-weight:650;color:inherit}
.media-brand small {font-size:12px;color:var(--muted,#95a199)}
.media-head .media-tabs {display:flex;align-items:center;gap:2px;max-width:100%;padding:3px;border:1px solid var(--line,#2a322f);border-radius:10px;background:color-mix(in srgb,currentColor 5%,transparent);box-sizing:border-box;overflow:auto;margin:0}
.media-head .media-tabs .media-tab {display:inline-flex;box-sizing:border-box;flex-shrink:0;align-items:center;justify-content:center;gap:6px;border:0;margin:0;padding:0 14px;height:30px;min-height:30px;line-height:1;border-radius:7px;box-shadow:none;font-size:12px;font-weight:500;white-space:nowrap;color:var(--muted,#99a59f);background:transparent;text-decoration:none;transition:background .16s,color .16s}
.media-head .media-tabs .media-tab:hover {background:color-mix(in srgb,currentColor 6%,transparent);color:inherit}
.media-head .media-tabs .media-tab.active,.media-new {color:#06241a;background:#34d6a2;font-weight:650}
.media-head .media-tabs .media-tab:focus-visible {outline:2px solid #36cfa4;outline-offset:-2px}
.media-tab .work-count {border-radius:12px;padding:3px 7px;background:rgb(0 0 0 / 12%);font:600 11px/1 ui-monospace,monospace}
.media-new {box-sizing:border-box;flex-shrink:0;height:32px;padding:0 12px;border-radius:7px;font-size:12px;border:0;cursor:pointer;white-space:nowrap}
.media-new:hover {background:#54dfb3;color:#06241a}
.media-new:focus-visible {outline:2px solid #36cfa4;outline-offset:2px}
:is(html,body)[data-theme="light"] .media-head .media-tabs .media-tab.active,
:is(html,body)[data-theme="light"] .media-new {background:#08775e;color:#fff}
:is(html,body)[data-theme="light"] .media-new:hover {background:#06604c}
.media-head[hidden],.media-head .media-tabs .media-tab[hidden],.media-new[hidden] {display:none!important}
@media(max-width:700px){.media-brand small{display:none}.media-head .media-tabs .media-tab{padding:0 9px}}
@media(max-width:500px){.media-head .media-tabs{width:100%}.media-head .media-tabs .media-tab{flex:1 0 auto;padding:0 5px;gap:4px}}
.toolbar-right-actions { display:flex; align-items:center; gap:10px; margin-left:auto }
.media-works .market-toolbar {flex-wrap:wrap;align-items:center!important;gap:8px!important;padding:0 0 6px!important;border-top:0!important;margin-bottom:6px!important;justify-content:flex-start!important}
.media-works .market-toolbar .market-search {flex:0 1 220px!important;min-width:150px!important}
.media-works .market-toolbar label span {position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
.media-works .market-toolbar label select,.media-works .market-toolbar label input {min-width:0!important;height:32px!important;font-size:12px!important}
.media-works .market-toolbar label select {width:clamp(120px,12vw,170px)}
.media-works .market-toolbar .toolbar-right-actions {gap:7px;flex-wrap:wrap;justify-content:flex-end}
.media-works .work-pills {display:flex;flex-direction:row-reverse;flex-wrap:wrap-reverse;gap:6px;align-items:center;justify-content:space-between;margin:0 0 10px}
.media-works .work-pills .market-filter-row {margin:0!important;gap:6px!important}
.media-works .work-pills .market-filter-row button {min-height:28px!important;padding:0 10px!important}
@media (max-width:850px){
  .media-works .market-toolbar {flex-flow:row wrap}
  .media-works .market-toolbar .market-search {flex-grow:1!important}
  .media-works .market-toolbar label:not(.market-search) {flex:1 1 110px;min-width:0}
  .media-works .market-toolbar label select {width:100%}
}
.view-mode-switch { display:inline-flex; gap:4px }
.task-identity { pointer-events:auto }
.card-badges { position:absolute; right:12px; top:12px }
.badge-status { display:inline-flex; padding:4px 8px; border-radius:999px; background:var(--subtle,var(--studio-button)); color:var(--muted); font-size:11px }
.badge-status.draining, .badge-status.original-only { color:var(--amber, #d89a45) }
.badge-status.succeeded { color:var(--accent,var(--green)) }
.badge-status.failed { color:var(--danger,var(--rose)) }
.card-queue-reason { margin-top:6px; font-size:11px; line-height:1.45; color:var(--amber, #d89a45) }
.empty { padding:42px 20px; color:var(--muted); text-align:center }
.task-table-wrap { width:100%; overflow-x:auto; border:1px solid var(--line); border-radius:12px; background:var(--studio-panel,rgba(255,255,255,0.02)) }
.task-table { width:100%; border-collapse:collapse; font-size:13px }
.task-table th,.task-table td { padding:10px 12px; text-align:left; border-bottom:1px solid var(--line); vertical-align:middle }
.task-table th { font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase }
.task-table tbody tr { cursor:pointer; transition:background 0.14s ease }
.task-table tbody tr:hover { background:var(--studio-button,rgba(255,255,255,0.04)) }
.table-thumb-cell { width:88px }
.table-thumb-img { width:80px; height:46px; object-fit:cover; border-radius:6px; display:block }
.table-thumb-empty { display:inline-flex; align-items:center; justify-content:center; width:80px; height:46px; border-radius:6px; border:1px solid var(--line); color:var(--muted); font-size:11px }
.table-title { font-weight:600; color:var(--paper,var(--ink)) }
.table-sub { max-width:340px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--muted); font-size:12px }
.table-actions { display:flex; gap:6px; flex-wrap:wrap }
.detail-top-actions { display:flex; justify-content:flex-end; flex-wrap:wrap; gap:8px; margin-bottom:16px }
.detail-header-card { margin-bottom:16px; padding:16px 18px }
.detail-title-line { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:6px }
.detail-title-line h2 { margin:0; font-size:18px }
.detail-badges { display:flex; align-items:center; gap:8px }
.detail-error-banner { margin:8px 0 0; padding:8px 12px; border-radius:8px; border:1px solid var(--rose,#ff8068); color:var(--rose,#ff8068); font-size:12px }
.cleanup-notice-banner { display:flex; align-items:center; justify-content:space-between; gap:12px; margin:0 0 12px; padding:10px 14px; border-radius:10px; border:1px solid var(--line); background:var(--studio-panel,rgba(255,255,255,0.03)); color:var(--paper,var(--ink)); font-size:13px }
.detail-grid { display:grid; grid-template-columns:minmax(0,1.35fr) minmax(0,1fr); gap:16px }
.detail-media-card,.detail-meta-card { padding:16px 18px }
.detail-media-card h3,.detail-meta-card h3 { margin:0 0 12px; font-size:15px }
.detail-video-box { border-radius:10px; overflow:hidden; background:#0b0d0c; border:1px solid var(--line) }
.detail-video-player { width:100%; max-height:540px; display:block }
.detail-prompt-box { padding:12px; border-radius:8px; border:1px solid var(--line); background:var(--studio-button,rgba(255,255,255,0.03)); font-size:13px; line-height:1.6; white-space:pre-wrap; word-break:break-word; margin-bottom:14px }
.detail-refs-list { display:grid; gap:12px }
.detail-ref-item { padding:10px; border-radius:8px; border:1px solid var(--line); background:var(--studio-button,rgba(255,255,255,0.02)) }
.detail-ref-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px; font-size:12px }
.detail-ref-img-btn { padding:0; border:0; background:none; cursor:zoom-in; display:block; max-width:220px }
.detail-ref-img-btn img { width:100%; border-radius:6px; border:1px solid var(--line); display:block }
.detail-ref-video { width:100%; max-height:220px; border-radius:6px; display:block }
.detail-ref-audio { width:100% }
.mcp-status-grid { margin-bottom:20px }
.mcp-kv { display:grid; grid-template-columns:auto 1fr; gap:8px 16px; margin:12px 0 0; font-size:13px }
.mcp-kv dt { color:var(--muted) }
.mcp-kv dd { margin:0; color:var(--paper,var(--ink)) }
.mcp-subheading { font-size:16px; margin:20px 0 12px }
.preview-img-dialog img { max-width:100%; max-height:75vh; display:block; margin:0 auto; border-radius:8px }
@media (max-width: 900px) { .detail-grid { grid-template-columns:1fr } }
@media (max-width: 720px) { .token-form { flex-direction:column } }
</style>
