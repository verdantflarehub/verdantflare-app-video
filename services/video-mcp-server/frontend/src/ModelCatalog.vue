<script setup lang="ts">
import { computed, onMounted, onBeforeUnmount, ref, watch } from 'vue'
import { apiRequest, getWujieHost } from './wujie'
import '../model-catalog.js'
import '../model-catalog.css'

const props = defineProps<{ token: string; base: string }>()
const { isWujie } = getWujieHost()
const canLoad = computed(() => isWujie || Boolean(props.token))
const root = ref<HTMLElement>()
let view: { load(): void; destroy(): void; clear(): void } | undefined
let timer: ReturnType<typeof setInterval> | undefined
const refresh = () => { if (canLoad.value && document.visibilityState === 'visible') view?.load() }
onMounted(() => {
  const Catalog = (globalThis as unknown as { VideoCatalogView: new (root: HTMLElement, fetch: () => Promise<unknown>) => NonNullable<typeof view> }).VideoCatalogView
  view = new Catalog(root.value!, async () => {
    return await apiRequest({ method: 'GET', path: '/api/model-catalog', token: props.token, base: props.base })
  })
  if (canLoad.value) view.load()
  timer = setInterval(refresh, 30000)
  document.addEventListener('visibilitychange', refresh)
})
watch(() => props.token, () => { if (!isWujie) { view?.clear(); if (props.token) view?.load() } })
watch(() => props.base, () => { if (!isWujie) { view?.clear(); refresh() } })
onBeforeUnmount(() => { if (timer) clearInterval(timer); document.removeEventListener('visibilitychange', refresh); view?.destroy() })
</script>
<template><div class="mcp-video-catalog" ref="root" /></template>
