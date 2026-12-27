export interface StudioAppRequestInput {
  method: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'
  path: string
  body?: unknown
}

export interface StudioAppResponse<T = unknown> {
  status: number
  headers?: Record<string, string>
  requestId?: string
  data?: T
  json?: T
}

export interface StudioAppSDK {
  app: {
    request: <T = unknown>(input: StudioAppRequestInput) => Promise<StudioAppResponse<T>>
  }
  theme?: {
    get?: () => 'light' | 'dark' | { mode?: 'light' | 'dark'; theme?: 'light' | 'dark' } | string
    subscribe?: (cb: (next: unknown) => void) => (() => void) | void
  }
  navigation?: {
    get?: () => string | { path?: string; subPath?: string }
    subscribe?: (cb: (next: unknown) => void) => (() => void) | void
    request?: (input: { target: 'app' | 'appcenter'; path: string; replace?: boolean }) => Promise<unknown> | void
  }
  contentPreferences?: {
    get?: () => { showNsfw?: boolean; includeNsfw?: boolean } | unknown
    subscribe?: (cb: (next: unknown) => void) => (() => void) | void
  }
  lifecycle?: {
    subscribe?: (cb: (state: string | { state?: string }) => void) => (() => void) | void
  }
  capabilities?: {
    has?: (cap: string) => boolean
    call?: <T = unknown>(cap: string, payload?: unknown) => Promise<T>
  }
  media?: {
    preview?: (input: { bytes: ArrayBuffer; mime: string; title: string; gallery?: { id: string; index: number; count: number } }) => Promise<unknown> | void
  }
}

export interface StudioDashboardHost {
  ready?: () => void
  resize?: (height: number) => void
  setDirty?: (dirty: boolean) => void
  reportError?: (err: { code: string; message: string }) => void
  getScroll?: () => number
  restoreScroll?: (top: number) => void
}

export interface WujieBridge {
  isWujie: boolean
  appSDK: StudioAppSDK | null
  dashboardHost: StudioDashboardHost | null
}

export function getWujieHost(): WujieBridge {
  const g = globalThis as unknown as {
    $wujie?: {
      props?: {
        appSDK?: StudioAppSDK
        sdk?: StudioAppSDK
        dashboardHost?: StudioDashboardHost
        host?: StudioDashboardHost
      }
    }
  }
  const props = g.$wujie?.props
  const appSDK = props?.appSDK ?? props?.sdk ?? null
  const dashboardHost = props?.dashboardHost ?? props?.host ?? null
  return {
    isWujie: Boolean(appSDK && dashboardHost),
    appSDK,
    dashboardHost,
  }
}

export function extractThemeMode(val: unknown): 'light' | 'dark' {
  if (typeof val === 'string') {
    return val.toLowerCase() === 'light' ? 'light' : 'dark'
  }
  if (val && typeof val === 'object') {
    const rec = val as Record<string, unknown>
    const mode = String(rec.mode ?? rec.theme ?? rec.colorScheme ?? 'dark').toLowerCase()
    return mode === 'light' ? 'light' : 'dark'
  }
  return 'dark'
}

export function extractSubPath(val: unknown): string {
  let raw = '/'
  if (typeof val === 'string') {
    raw = val
  } else if (val && typeof val === 'object') {
    const rec = val as Record<string, unknown>
    if (typeof rec.path === 'string') raw = rec.path
    else if (typeof rec.subPath === 'string') raw = rec.subPath
  }
  const clean = raw.split('?')[0].split('#')[0].trim()
  if (!clean) return '/'
  return clean.startsWith('/') ? clean : `/${clean}`
}

export class ApiHttpError extends Error {
  status: number
  code?: string
  constructor(status: number, message: string, code?: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

export async function apiRequest<T = unknown>(opts: {
  method?: 'GET' | 'POST' | 'DELETE'
  path: string
  body?: unknown
  token?: string
  base?: string
}): Promise<T> {
  const method = opts.method ?? 'GET'
  const { isWujie, appSDK } = getWujieHost()
  if (isWujie && appSDK) {
    const res = await appSDK.app.request<T>({
      method,
      path: opts.path,
      ...(opts.body !== undefined ? { body: opts.body } : {}),
    })
    const status = Number(res?.status ?? 500)
    const bodyPayload = res?.data !== undefined ? res.data : res?.json
    if (status < 200 || status >= 300) {
      const payload = (bodyPayload ?? {}) as Record<string, unknown>
      const code = typeof payload.code === 'string' ? payload.code : undefined
      const msg =
        status === 401
          ? 'Token 无效或已过期'
          : typeof payload.error === 'string'
            ? `请求失败（${status}）：${payload.error}`
            : `请求失败（${status}）`
      throw new ApiHttpError(status, msg, code)
    }
    return bodyPayload as T
  }

  const base = opts.base ?? ''
  const headers: Record<string, string> = {}
  if (opts.token) {
    headers.Authorization = `Bearer ${opts.token}`
  }
  if (opts.body !== undefined) {
    headers['Content-Type'] = 'application/json'
  }
  const response = await fetch(`${base}${opts.path}`, {
    method,
    headers,
    body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
  })
  if (!response.ok) {
    const msg = response.status === 401 ? 'Token 无效或已过期' : `请求失败（${response.status}）`
    throw new ApiHttpError(response.status, msg)
  }
  return (await response.json()) as T
}

export interface DashboardQueryParams {
  page: number
  page_size: number
  channel: string
  project_id: string
  status: string
  q: string
}

export async function fetchDashboardData<T = unknown>(
  params: DashboardQueryParams,
  token: string,
  base: string,
): Promise<T> {
  const { isWujie } = getWujieHost()
  if (isWujie) {
    try {
      return await apiRequest<T>({
        method: 'POST',
        path: '/api/dashboard/query',
        body: params,
      })
    } catch (err) {
      if (
        err instanceof ApiHttpError &&
        err.status === 403 &&
        params.page === 1 &&
        params.channel === 'all' &&
        params.project_id === 'all' &&
        params.status === 'all' &&
        !params.q
      ) {
        return await apiRequest<T>({ method: 'GET', path: '/api/dashboard' })
      }
      throw err
    }
  }
  const qs = new URLSearchParams({
    page: String(params.page),
    page_size: String(params.page_size),
    channel: params.channel,
    project_id: params.project_id,
    status: params.status,
    q: params.q,
  })
  return await apiRequest<T>({
    method: 'GET',
    path: `/api/dashboard?${qs.toString()}`,
    token,
    base,
  })
}

function base64ToBytes(b64: string): Uint8Array<ArrayBuffer> {
  const bin = atob(b64)
  const buf = new ArrayBuffer(bin.length)
  const out = new Uint8Array(buf)
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i)
  }
  return out
}

export async function fetchTaskThumbnailBlob(taskId: string, token: string, base: string): Promise<Blob> {
  const { isWujie } = getWujieHost()
  const encoded = encodeURIComponent(taskId)
  if (isWujie) {
    const payload = await apiRequest<{ media_type?: string; data_b64?: string }>({
      method: 'GET',
      path: `/api/tasks/${encoded}/thumbnail-json`,
    })
    if (!payload?.data_b64) throw new Error('Empty thumbnail payload')
    const bytes = base64ToBytes(payload.data_b64)
    if (!bytes.byteLength) throw new Error('Empty preview')
    return new Blob([bytes], { type: payload.media_type || 'image/jpeg' })
  }
  const response = await fetch(`${base}/api/tasks/${encoded}/thumbnail`, {
    headers: { Authorization: `Bearer ${token}` },
  })
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  const blob = await response.blob()
  if (!blob.size) throw new Error('Empty preview')
  return blob
}

interface MediaChunkResponse {
  media_type?: string
  size?: number
  chunk_index?: number
  total_chunks?: number
  data_b64?: string
}

export async function fetchChunkedMediaBlob(
  kind: 'task' | 'artifact',
  id: string,
  token: string,
  base: string,
  fallbackMediaType = 'video/mp4',
): Promise<Blob> {
  const { isWujie } = getWujieHost()
  const encoded = encodeURIComponent(id)
  if (isWujie) {
    const prefix = kind === 'task' ? `/api/tasks/${encoded}/video-chunk` : `/api/artifacts/${encoded}/chunk`
    const first = await apiRequest<MediaChunkResponse>({
      method: 'GET',
      path: `${prefix}/0`,
    })
    const mediaType = first?.media_type || fallbackMediaType
    const totalChunks = Math.max(1, Number(first?.total_chunks ?? 1))
    const parts: BlobPart[] = []
    if (first?.data_b64) {
      parts.push(base64ToBytes(first.data_b64))
    }
    for (let idx = 1; idx < totalChunks; idx++) {
      const next = await apiRequest<MediaChunkResponse>({
        method: 'GET',
        path: `${prefix}/${idx}`,
      })
      if (next?.data_b64) {
        parts.push(base64ToBytes(next.data_b64))
      }
    }
    return new Blob(parts, { type: mediaType })
  }

  const url = kind === 'task' ? `${base}/api/tasks/${encoded}/content` : `${base}/artifacts/${encoded}/content`
  const headers: Record<string, string> = {}
  if (token && kind === 'task') {
    headers.Authorization = `Bearer ${token}`
  }
  const response = await fetch(url, { headers })
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return await response.blob()
}

// A completed order is never a private Video artifact or a chunk stream.
type FilmTask = {
  video_task_id: string; project_id: string; artifact_id?: string | null
  media?: {sha256?: string; size?: number} | null
}

export async function checkOrderFilm(task: FilmTask, mime: string): Promise<void> {
  const receipt = await filmReceipt(task, 'metadata')
  if (receipt.mime !== mime) throw Error('成片类型不一致')
}

async function filmReceipt(task: FilmTask, mode: 'metadata' | 'download', role?: 'original' | 'corrected') {
  const { appSDK, isWujie } = getWujieHost()
  const { video_task_id, project_id, artifact_id } = task
  const { sha256, size } = task.media ?? {}
  const operator = /^((vec|vls|hcs|hmt)-[0-9]{14}-[0-9]{4,}|tela-[0-9]{14}-[0-9]{4,19})$/.test(video_task_id)
  if (!isWujie || !appSDK?.capabilities?.call || (operator ? role : !/^video_task_[a-f0-9]{32}$/.test(video_task_id))
      || !artifact_id || !/^vfa1_[a-f0-9]{8}-[a-f0-9]{4}-7[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(artifact_id)
      || !project_id || !sha256 || !/^[a-f0-9]{64}$/.test(sha256)
      || !size || !Number.isSafeInteger(size) || size < 1 || size > 1 << 30) throw Error('成片读取权限或版本信息不完整')
  const receipt = await appSDK.capabilities.call<Record<string, unknown>>('artifact.read', {
    mode, video_task_id, project_id, artifact_id, ...(role ? {video_role:role} : {}),
  })
  if (receipt?.status !== 'hit' || receipt.artifact_id !== artifact_id || receipt.size !== size ||
      receipt.sha256 !== sha256 || (receipt.mime !== 'video/mp4' && (receipt.mime !== 'video/webm' || role || operator)))
    throw Error('成片回执不一致')
  return {mime:receipt.mime, size, sha256, content_path:receipt.content_path}
}

export async function readOrderFilm(task: FilmTask, role?: 'original' | 'corrected'): Promise<Blob> {
  const receipt = await filmReceipt(task, 'download', role)
  const {size, sha256} = receipt
  const handle = '[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}'
  const path = receipt?.content_path
  if (typeof path !== 'string' ||
      !new RegExp('^/studio/dashboards/' + handle + '/content/' + handle + '$').test(path)) throw Error('成片回执不一致')
  const response = await fetch(path, {credentials:'same-origin', mode:'same-origin', redirect:'error', cache:'no-store'})
  if (response.status !== 200 || response.headers.get('content-type')?.split(';')[0] !== receipt.mime
      || Number(response.headers.get('content-length')) !== size) throw Error('成片不可用')
  const file = await response.blob()
  if (file.size !== size) throw Error('成片长度不符')
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer()))
  if (Array.from(hash, x => x.toString(16).padStart(2, '0')).join('') !== sha256) throw Error('成片校验失败')
  return file
}
