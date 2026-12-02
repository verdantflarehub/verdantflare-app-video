<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import higgsfieldLogo from '../assets/higgsfield.svg?raw'
import ModelCatalog from './ModelCatalog.vue'

type Task = {
  video_task_id: string
  project_id: string
  idempotency_key?: string
  title: string
  service: string
  route?: string
  model?: string
  artifact_id?: string | null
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
  content_rating?: string
  media?: { width?: number; height?: number; frame_rate?: number | string; frames?: number; duration_seconds?: number; sha256?: string }
  timing?: { total_seconds?: number | null }
  delivery?: { timing?: { chain_active_seconds?: number | null } } | null
}

const base = location.pathname.split('/dashboard')[0]
const tokenKey = `verdantflare.video.dashboard.token:${base}`
const token = ref(localStorage.getItem(tokenKey) || '')
const connected = ref(false)
const loading = ref(false)
const loadingMore = ref(false)
const loadMoreError = ref('')
const error = ref('')
const active = ref<'tasks' | 'models' | 'mcp'>('tasks')
const tasks = ref<Task[]>([])
const query = ref('')
const status = ref('all')
const channel = ref('all')
const project = ref('all')
const channels = ref<{ id: string; label: string }[]>([])
const projects = ref<{ id: string; label: string }[]>([])
const counts = ref<Record<string, number>>({})
const total = ref(0)
const page = ref(1)
const sentinelRef = ref<HTMLElement | null>(null)
const thumbUrls = ref<Record<string, string>>({})
const thumbErrors = ref<Record<string, boolean>>({})
const openMenuId = ref<string | null>(null)
const pendingDelete = ref<Task | null>(null)
const pendingEdit = ref<Task | null>(null)
const editTitleValue = ref('')
const showCleanupModal = ref(false)
const cleanUnknown = ref(true)
const cleanFailed = ref(false)
const actionBusy = ref(false)
const thumbInFlight = new Set<string>()
let scrollObserver: IntersectionObserver | null = null

const labels: Record<string, string> = { queued: '排队中', running: '渲染中', succeeded: '已完成', failed: '失败', cancelled: '已取消' }
const generation = new Set(['h3', 'h3-sol', 'h3-vdn', 'h3-fasth3', 'h3-singularity', 'regenerate_2k', 'character_swap', 'lipsync', 'world_reconstruct', 'fal', 'grok', 'google', 'google-flow', 'higgsfield'])
const localProcessing = new Set(['h3-latent-upscale', 'sr', 'interpolate', 'depth', 'world_reconstruct'])
const operations: Record<string, string> = { h3: '视频生成', 'h3-sol': '视频生成', 'h3-vdn': '视频生成', 'h3-fasth3': '视频生成', 'h3-singularity': '视频生成', regenerate_2k: '2K 潜空间重生成', character_swap: '视频角色替换', lipsync: '视频口型同步', world_reconstruct: '3D 场景重建（WorldMirror 2.0）', fal: '视频生成', 'h3-latent-upscale': 'H3 潜空间超分', sr: '视频超分', interpolate: '视频补帧', depth: '深度视频' }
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
const routeName = (task: Task) => task.presentation?.channel_label || (localProcessing.has(task.service) ? '本地' : '未记录渠道')
const isLocalIcon = (task: Task) => task.presentation?.channel_icon === 'local' || localProcessing.has(task.service)
const isDrainingQueue = (task: Task) => Boolean(task.status === 'queued' && task.gpu_queue && (task.gpu_queue.lease_state === 'draining' || task.gpu_queue.waiting_reason === 'draining_peer' || task.gpu_queue.blocking_reason === 'draining_evictable_peer'))
const statusLabel = (task: Task) => {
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
const hasResultPreview = (task: Task) => task.status === 'succeeded' && Boolean(task.artifact_id || (['higgsfield', 'google-flow'].includes(task.service) && task.media?.sha256))
const thumbStatusText = (task: Task) => {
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
  if (shortSide >= 720) return '720p'
  if (shortSide >= 480) return '480p'
  if (task.service === 'regenerate_2k') return '2K'
  if (isH3) return '768p'
  if (route === 'fal' || task.service === 'fal') return '480p'
  if (task.service === 'higgsfield' || task.service === 'grok') return '720p'
  return ''
}
const taskFps = (task: Task) => `${task.media?.frame_rate || 24}FPS`
const taskDuration = (task: Task) => {
  if (task.duration_seconds != null && Number.isFinite(Number(task.duration_seconds))) return `${task.duration_seconds}S`
  if (task.media?.duration_seconds != null && Number(task.media.duration_seconds) > 0) return `${Math.round(Number(task.media.duration_seconds) * 10) / 10}S`
  const frames = Number(task.media?.frames)
  const rawFps = task.media?.frame_rate
  const fps = typeof rawFps === 'number' ? rawFps : typeof rawFps === 'string' && /^\d+\/\d+$/.test(rawFps) ? Number(rawFps.split('/')[0]) / Math.max(1, Number(rawFps.split('/')[1])) : Number(rawFps)
  if (Number.isFinite(frames) && frames > 0 && Number.isFinite(fps) && fps > 0) return `${Math.round((frames / fps) * 10) / 10}S`
  return ''
}
const isFalChannel = (task: Task) => task.presentation?.channel_icon === 'fal' || task.presentation?.channel_label === 'fal.ai' || task.route === 'fal' || task.service === 'fal'
const date = (value: string) => new Date(value).toLocaleString()
const duration = (task: Task) => {
  const chain = task.delivery?.timing?.chain_active_seconds
  if (chain != null && Number.isFinite(Number(chain)) && Number(chain) > 0) return `${Math.floor(Number(chain))}s`
  return task.timing?.total_seconds != null ? `${Math.floor(task.timing.total_seconds)}s` : '—'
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

function revokeAllThumbnails() {
  for (const url of Object.values(thumbUrls.value)) URL.revokeObjectURL(url)
  thumbUrls.value = {}
  thumbErrors.value = {}
  thumbInFlight.clear()
}

async function fetchThumbnail(task: Task, force = false) {
  const id = task.video_task_id
  if (!token.value || !hasResultPreview(task) || document.hidden) return
  if (!force && (thumbUrls.value[id] || thumbErrors.value[id] || thumbInFlight.has(id))) return
  if (force) delete thumbErrors.value[id]
  thumbInFlight.add(id)
  try {
    const response = await fetch(`${base}/api/tasks/${encodeURIComponent(id)}/thumbnail`, {
      headers: { Authorization: `Bearer ${token.value}` },
    })
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const blob = await response.blob()
    if (!blob.size) throw new Error('Empty preview')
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
    while (idx < queue.length && !document.hidden) {
      const item = queue[idx++]
      await fetchThumbnail(item)
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, queue.length) }, () => worker()))
}

let loadRevision = 0
async function load() {
  const revision = ++loadRevision
  if (!token.value) return
  loading.value = true; loadingMore.value = false; loadMoreError.value = ''; error.value = ''
  page.value = 1
  try {
    const params = new URLSearchParams({ page: '1', page_size: '24', channel: channel.value, project_id: project.value, status: status.value, q: query.value.trim() })
    const response = await fetch(`${base}/api/dashboard?${params}`, { headers: { Authorization: `Bearer ${token.value}` } })
    if (!response.ok) throw new Error(response.status === 401 ? 'Token 无效或已过期' : `请求失败（${response.status}）`)
    const data = await response.json()
    if (revision !== loadRevision) return
    tasks.value = data.tasks || []
    channels.value = data.channels || []
    projects.value = data.project_options || (data.projects || []).map((id: string, i: number) => ({ id, label: `未分类 · 历史项目 ${i + 1}（名称不可用）` }))
    counts.value = data.counts || {}
    total.value = data.total || 0
    connected.value = true
    void loadThumbnails(tasks.value)
    await nextTick()
    setupObserver()
  } catch (cause) {
    if (revision !== loadRevision) return
    connected.value = false
    error.value = cause instanceof Error ? cause.message : '连接失败'
  } finally {
    if (revision === loadRevision) loading.value = false
  }
}

async function loadMore() {
  if (!token.value || loading.value || loadingMore.value || !hasMore.value || document.hidden) return
  const revision = loadRevision
  const nextPage = page.value + 1
  loadingMore.value = true
  loadMoreError.value = ''
  try {
    const params = new URLSearchParams({ page: String(nextPage), page_size: '24', channel: channel.value, project_id: project.value, status: status.value, q: query.value.trim() })
    const response = await fetch(`${base}/api/dashboard?${params}`, { headers: { Authorization: `Bearer ${token.value}` } })
    if (!response.ok) throw new Error(`请求失败（${response.status}）`)
    const data = await response.json()
    if (revision !== loadRevision) return
    page.value = nextPage
    total.value = data.total || total.value
    tasks.value = mergeTasks(tasks.value, data.tasks || [])
    void loadThumbnails(data.tasks || [])
    await nextTick()
    if (scrollObserver && sentinelRef.value && hasMore.value) {
      scrollObserver.unobserve(sentinelRef.value)
      scrollObserver.observe(sentinelRef.value)
    }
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

function openTask(task: Task) { location.href = `${base}/dashboard/tasks/${encodeURIComponent(task.video_task_id)}` }
function toggleMenu(task: Task) {
  openMenuId.value = openMenuId.value === task.video_task_id ? null : task.video_task_id
}
function closeMenu() {
  openMenuId.value = null
}
function editTaskTitle(task: Task) {
  closeMenu()
  pendingEdit.value = task
  editTitleValue.value = task.title || '视频任务'
}
async function submitEditTitle() {
  const task = pendingEdit.value
  if (!task || actionBusy.value) return
  const current = task.title || '视频任务'
  const trimmed = editTitleValue.value.trim()
  if (!trimmed || trimmed === current) {
    pendingEdit.value = null
    return
  }
  actionBusy.value = true
  try {
    const response = await fetch(`${base}/api/tasks/${encodeURIComponent(task.video_task_id)}/title`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${token.value}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: trimmed }),
    })
    if (!response.ok) throw new Error(`请求失败（${response.status}）`)
    pendingEdit.value = null
    await load()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '更新名称失败'
  } finally {
    actionBusy.value = false
  }
}
async function toggleTaskNsfw(task: Task) {
  closeMenu()
  const action = task.content_rating === 'nsfw' ? 'clear' : 'mark'
  const reason = action === 'mark' ? 'manual_mark_nsfw' : 'manual_clear_nsfw'
  try {
    const response = await fetch(`${base}/api/tasks/${encodeURIComponent(task.video_task_id)}/content-rating`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${token.value}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, reason }),
    })
    if (!response.ok) throw new Error(`请求失败（${response.status}）`)
    await load()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '更新分级失败'
  }
}
function deleteTask(task: Task) {
  closeMenu()
  pendingDelete.value = task
}
async function confirmDeleteTask() {
  const task = pendingDelete.value
  if (!task || actionBusy.value) return
  actionBusy.value = true
  try {
    const response = await fetch(`${base}/api/tasks/${encodeURIComponent(task.video_task_id)}/delete`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${token.value}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    })
    if (!response.ok) throw new Error(`请求失败（${response.status}）`)
    pendingDelete.value = null
    tasks.value = tasks.value.filter((t) => t.video_task_id !== task.video_task_id)
    await load()
  } catch (cause) {
    pendingDelete.value = null
    error.value = cause instanceof Error ? cause.message : '删除任务失败'
  } finally {
    actionBusy.value = false
  }
}
const canCleanup = computed(() => (counts.value.unknown || 0) > 0 || (counts.value.failed || 0) > 0)
const cleanupSelectedCount = computed(() => (cleanUnknown.value ? (counts.value.unknown || 0) : 0) + (cleanFailed.value ? (counts.value.failed || 0) : 0))
function openCleanupModal() {
  const u = counts.value.unknown || 0
  const f = counts.value.failed || 0
  cleanUnknown.value = u > 0
  cleanFailed.value = u === 0 && f > 0
  showCleanupModal.value = true
}
async function confirmCleanup() {
  if (actionBusy.value || (!cleanUnknown.value && !cleanFailed.value)) return
  actionBusy.value = true
  try {
    const response = await fetch(`${base}/api/tasks/_cleanup/delete`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${token.value}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ clean_unknown: cleanUnknown.value, clean_failed: cleanFailed.value }),
    })
    if (!response.ok) throw new Error(`请求失败（${response.status}）`)
    showCleanupModal.value = false
    await load()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '清理任务失败'
  } finally {
    actionBusy.value = false
  }
}
function saveToken() { localStorage.setItem(tokenKey, token.value); load() }
function clearToken() { token.value = ''; localStorage.removeItem(tokenKey); connected.value = false; tasks.value = []; revokeAllThumbnails() }
watch([channel, project, query, status], () => { tasks.value = []; load() })
onMounted(() => {
  document.addEventListener('click', closeMenu)
  void load()
})
onBeforeUnmount(() => {
  document.removeEventListener('click', closeMenu)
  scrollObserver?.disconnect()
  revokeAllThumbnails()
})
</script>

<template>
  <header class="site-header"><div class="nav"><a class="brand" href="#"><span class="brand-mark" /><span>VerdantFlare</span><span class="brand-tag">VIDEO MCP</span></a><div class="nav-actions"><span class="pill-badge">{{ connected ? '已连接' : '等待连接' }}</span><button class="button" @click="token ? clearToken() : undefined">{{ token ? '清除 Token' : '未配置 Token' }}</button></div></div></header>
  <div class="workspace"><aside class="workspace-nav" aria-label="业务导航"><p>WORKSPACE</p><button v-for="item in [['tasks','01 / TASKS'],['models','02 / MODELS'],['mcp','03 / MCP']]" :key="item[0]" class="nav-link" :class="{ selected: active === item[0] }" @click="active = item[0] as typeof active">{{ item[1] }}</button></aside>
    <main class="market-page">
      <section v-if="!token" class="market-wrap business-section"><h1>连接 Video MCP</h1><p class="business-muted">使用工作区 Token 读取真实任务、模型和服务状态。</p><form class="token-form" @submit.prevent="saveToken"><input data-testid="token-input" v-model="token" type="password" autocomplete="off" placeholder="Video MCP Token" required /><button data-testid="connect-token" class="button primary">连接</button></form></section>
      <section v-else-if="active === 'tasks'" data-testid="tasks-view" class="market-wrap business-section"><h1>任务</h1><p class="business-muted">视频生成与处理任务 · {{ total }} 条</p><div class="market-toolbar"><label class="market-search"><span>任务 / 项目 / Prompt</span><input data-testid="task-search" v-model="query" type="search" placeholder="搜索任务编号、提示词或项目…" /></label><label><span>渠道</span><select data-testid="channel-filter" v-model="channel"><option value="all">全部渠道</option><option v-for="item in channels" :key="item.id" :value="item.id">{{ item.label }}</option></select></label><label><span>所属项目</span><select data-testid="project-filter" v-model="project"><option value="all">全部项目</option><option v-for="item in projects" :key="item.id" :value="item.id">{{ item.label }}</option></select></label><button type="button" class="button" :class="{ 'amber-cleanup': (counts.unknown || 0) > 0 }" :disabled="!canCleanup" @click="openCleanupModal">清理</button></div><div class="market-filter-row"><button v-for="item in [['all','全部状态'],['queued','⏳ 排队中'],['running','⚡ 渲染中'],['unknown','⚠ 待核对'],['succeeded','✓ 已完成'],['failed','✕ 失败'],['cancelled','已取消']]" :key="item[0]" :class="{ active: status === item[0], 'amber-chip': item[0] === 'unknown' && (counts.unknown || 0) > 0 }" @click="status = item[0]">{{ item[1] }} <span v-if="item[0] !== 'all'">{{ counts[item[0]] || 0 }}</span></button></div><p v-if="loading" class="empty">正在读取任务…</p><p v-else-if="error" class="empty">{{ error }} <button class="button" @click="load">重试</button></p><p v-else-if="!filtered.length" class="empty">暂无符合条件的任务。</p><div v-else class="model-results grid"><article v-for="task in filtered" :key="task.video_task_id" data-testid="task-card" class="model-card" :class="{ 'menu-open': openMenuId === task.video_task_id }" role="link" tabindex="0" :aria-label="`查看 ${task.title || '视频任务'}`" @click="openTask(task)" @keydown.enter="openTask(task)"><div class="card-thumb-wrap"><img v-if="thumbUrls[task.video_task_id]" :src="thumbUrls[task.video_task_id]" alt="生成视频首帧" class="card-thumb-img" /><span v-else class="thumb-placeholder" :class="{ 'thumb-error': thumbErrors[task.video_task_id] }"><span>{{ thumbStatusText(task) }}</span><button v-if="thumbErrors[task.video_task_id]" type="button" class="button thumb-retry-btn" @click.stop="fetchThumbnail(task, true)">重试首帧</button></span><div class="task-identity generation-identity" :title="`${modelName(task)} × ${routeName(task)}`"><strong class="identity-model">{{ modelName(task) }}</strong><span class="identity-separator" aria-hidden="true">×</span><strong class="identity-channel"><svg v-if="task.service === 'google-flow'" class="channel-logo" width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" fill="none"><rect width="24" height="24" rx="6" fill="#1a73e8"/><path d="M5 15c3-7 5-7 7 0s4 6 7-1" stroke="white" stroke-width="2" stroke-linecap="round"/></svg><i v-else-if="task.presentation?.channel_icon === 'higgsfield'" class="channel-logo" aria-hidden="true" v-html="higgsfieldLogo" /><svg v-else-if="isLocalIcon(task)" class="channel-logo" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8m-4-4v4"/></svg><svg v-else-if="isFalChannel(task)" class="channel-logo" width="14" height="14" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><rect width="24" height="24" rx="6" fill="#6C3AED"/><path d="M8.5 7H15.5M8.5 12H13.5M8.5 7V17" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="15.5" cy="15.5" r="1.8" fill="#4CE39A"/></svg>{{ routeName(task) }}</strong></div><span class="card-badges"><span v-if="task.content_rating === 'nsfw'" class="badge-tag badge-nsfw" data-rating="nsfw">18+</span><span class="badge-status" :class="[task.status, { draining: isDrainingQueue(task) }]">{{ statusLabel(task) }}</span></span><div class="card-times"><span>{{ date(task.created_at) }}</span><span>总耗时 {{ duration(task) }}</span></div></div><div class="card-body"><div><div class="card-title-row">{{ task.title || '视频任务' }}</div><p class="card-prompt">{{ task.service === 'world_reconstruct' ? (task.prompt || operations[task.service]) : (generation.has(task.service) ? (task.prompt || '未提供提示词') : operations[task.service] || '视频处理') }}</p><p v-if="queueReasonText(task)" class="card-queue-reason" data-testid="card-queue-reason">阻塞原因：{{ queueReasonText(task) }}</p></div><div class="card-footer"><div class="model-tags"><span v-if="task.presentation?.generation_code" class="generation-type" tabindex="0" :title="task.presentation.generation_label" :data-tooltip="task.presentation.generation_label" :aria-label="`${task.presentation.generation_code} · ${task.presentation.generation_label}`">{{ task.presentation.generation_code }}</span><span v-if="generation.has(task.service) && taskResolution(task)">{{ taskResolution(task) }}</span><span v-if="generation.has(task.service) && task.aspect_ratio">{{ task.aspect_ratio }}</span><span v-if="taskDuration(task)">{{ taskDuration(task) }}</span><span v-if="generation.has(task.service)">{{ taskFps(task) }}</span></div><div class="card-more-wrap"><button type="button" class="card-more-btn" :data-menu-toggle="task.video_task_id" aria-label="更多操作" aria-haspopup="menu" :aria-expanded="openMenuId === task.video_task_id ? 'true' : 'false'" @click.stop="toggleMenu(task)">···</button><div v-if="openMenuId === task.video_task_id" class="card-action-menu open" role="menu" :data-menu-for="task.video_task_id" @click.stop><button type="button" class="card-action-item" role="menuitem" data-task-action="edit" :data-task-id="task.video_task_id" @click.stop="editTaskTitle(task)">编辑</button><button type="button" class="card-action-item" role="menuitem" data-task-action="toggle-nsfw" :data-task-id="task.video_task_id" :data-rating-action="task.content_rating === 'nsfw' ? 'clear' : 'mark'" @click.stop="toggleTaskNsfw(task)">{{ task.content_rating === 'nsfw' ? '移除 18+ 标记' : '标记为 18+ (NSFW)' }}</button><button type="button" class="card-action-item danger" role="menuitem" data-task-action="delete" :data-task-id="task.video_task_id" @click.stop="deleteTask(task)">删除</button></div></div></div></div></article></div><div ref="sentinelRef" class="market-filter-row"><span v-if="loadingMore">正在加载更多任务…（已加载 {{ filtered.length }} / 共 {{ total }} 条）</span><template v-else-if="loadMoreError"><span>加载更多失败：{{ loadMoreError }}（已保留 {{ filtered.length }} / 共 {{ total }} 条）</span><button class="button" @click="loadMore">重试加载</button></template><template v-else-if="hasMore"><span>已加载 {{ filtered.length }} / 共 {{ total }} 条</span><button class="button" @click="loadMore">加载更多</button></template><span v-else-if="total > 0">已加载全部 {{ total }} 条任务</span></div></section>
      <div v-if="pendingDelete" class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal-window modal-window-sm"><div class="modal-head"><strong>删除任务</strong><button type="button" class="button" @click="pendingDelete = null">关闭</button></div><div class="dialog-body"><p>确认删除任务「{{ pendingDelete.title || pendingDelete.video_task_id }}」吗？此操作不可恢复。</p><div class="actions"><button type="button" class="button" @click="pendingDelete = null">取消</button><button type="button" class="button danger" :disabled="actionBusy" @click="confirmDeleteTask">{{ actionBusy ? '删除中…' : '确认删除' }}</button></div></div></div></div>
      <div v-if="pendingEdit" class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal-window modal-window-sm"><div class="modal-head"><strong>编辑任务名称</strong><button type="button" class="button" @click="pendingEdit = null">关闭</button></div><form class="dialog-body" @submit.prevent="submitEditTitle"><div class="form-grid"><label class="full">任务名称（1–64 字）<input v-model="editTitleValue" maxlength="64" required /></label></div><div class="actions"><button type="button" class="button" @click="pendingEdit = null">取消</button><button type="submit" class="button primary" :disabled="actionBusy">{{ actionBusy ? '保存中…' : '保存名称' }}</button></div></form></div></div>
      <div v-if="showCleanupModal" class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal-window modal-window-sm"><div class="modal-head"><strong>清理任务</strong><button type="button" class="button" @click="showCleanupModal = false">关闭</button></div><div class="dialog-body"><p class="cleanup-dialog-desc">请选择需要批量统一清理的任务类别：</p><div class="cleanup-options"><label class="cleanup-check-card" :class="{ 'checked-amber': cleanUnknown }"><input v-model="cleanUnknown" type="checkbox" /><div class="cleanup-check-body"><div class="cleanup-check-top"><span class="cleanup-check-title">待核对 / 超时任务 <span class="cleanup-default-pill">默认勾选</span></span><span class="cleanup-count-badge amber">{{ counts.unknown || 0 }} 项</span></div><div class="cleanup-check-sub">先向渠道核对结果：若实际已成片则自动追回为「已完成」；若仍卡死、超时或连接断开，直接清理移除。</div></div></label><label class="cleanup-check-card" :class="{ 'checked-danger': cleanFailed }"><input v-model="cleanFailed" type="checkbox" /><div class="cleanup-check-body"><div class="cleanup-check-top"><span class="cleanup-check-title">已失败任务</span><span class="cleanup-count-badge danger">{{ counts.failed || 0 }} 项</span></div><div class="cleanup-check-sub">一并批量清理移除列表中所有「失败」的任务记录。</div></div></label></div><div class="cleanup-dialog-foot"><span class="cleanup-dialog-hint">共 {{ cleanupSelectedCount }} 项待清理</span><div class="actions"><button type="button" class="button" @click="showCleanupModal = false">取消</button><button type="button" class="button primary" :disabled="actionBusy || cleanupSelectedCount === 0" @click="confirmCleanup">{{ actionBusy ? '清理中…' : '确认清理' }}</button></div></div></div></div></div>
      <section v-else-if="active === 'models'" data-testid="models-view" class="market-wrap business-section"><h1>模型</h1><p class="business-muted">按模型或渠道查看用途、规格与资料状态。</p><ModelCatalog :token="token" :base="base" /></section>
      <section v-else data-testid="mcp-view" class="market-wrap business-section"><h1>MCP 服务</h1><p class="business-muted">连接状态：{{ connected ? '已连接' : '未知' }}</p><div class="business-card"><h3>Video MCP Server</h3><p>任务接入、编排、Artifact 和服务观测</p></div></section>
    </main>
  </div>
</template>

<style scoped>
.token-form { display:flex; gap:12px; max-width:560px; margin-top:24px }
.token-form input { flex:1; min-width:0; border:1px solid var(--line); border-radius:8px; padding:10px 12px; background:var(--subtle); color:var(--ink) }
.task-identity { pointer-events:auto }
.card-badges { position:absolute; right:12px; top:12px }
.badge-status { display:inline-flex; padding:4px 8px; border-radius:999px; background:var(--subtle); color:var(--muted); font-size:11px }
.badge-status.draining { color:var(--amber, #d89a45) }
.badge-status.succeeded { color:var(--accent) }
.badge-status.failed { color:var(--danger) }
.card-queue-reason { margin-top:6px; font-size:11px; line-height:1.45; color:var(--amber, #d89a45) }
.empty { padding:42px 20px; color:var(--muted); text-align:center }
@media (max-width: 720px) { .token-form { flex-direction:column } }
</style>

