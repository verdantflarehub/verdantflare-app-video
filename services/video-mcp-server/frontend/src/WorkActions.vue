<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'

const props = defineProps<{ id: string; open: boolean; rated: boolean; busy: boolean }>()
const emit = defineEmits(['toggle', 'close', 'edit', 'rating', 'delete'])
const trigger = ref<HTMLButtonElement>()
const menu = ref<HTMLElement>()

function dismiss() {
  emit('close')
}
function escape() {
  dismiss()
  trigger.value?.focus({ preventScroll: true })
}
function move(step: number) {
  const items = Array.from(menu.value?.querySelectorAll('button') || [])
  const index = items.findIndex(item => item.matches(':focus'))
  items[(index + step + items.length) % items.length]?.focus({ preventScroll: true })
}
function detach() {
  window.removeEventListener('resize', dismiss)
  window.removeEventListener('scroll', position, true)
}
function position() {
  const el = menu.value
  const rect = trigger.value?.getBoundingClientRect()
  if (!el || !rect || !el.showPopover) return
  if (rect.bottom < 0 || rect.top > innerHeight || rect.right < 0 || rect.left > innerWidth) {
    dismiss()
    return
  }
  const x = Math.max(6, Math.min(rect.right - el.offsetWidth, innerWidth - el.offsetWidth - 6))
  const y = rect.top >= el.offsetHeight + 12 ? rect.top - el.offsetHeight - 6 : rect.bottom + 6
  el.style.inset = Math.max(6, Math.min(y, innerHeight - el.offsetHeight - 6)) + 'px auto auto ' + x + 'px'
}
onBeforeUnmount(detach)
watch(() => props.open, open => {
  detach()
  const el = menu.value
  const button = trigger.value
  if (!open || !el || !button) return
  // A top-layer menu also escapes the table's horizontal scroll container.
  if (el.showPopover) {
    el.showPopover()
    position()
  }
  el.querySelector('button')?.focus({ preventScroll: true })
  window.addEventListener('resize', dismiss)
  window.addEventListener('scroll', position, true)
}, { flush: 'post' })
</script>

<template>
  <div class="card-more-wrap" @click.stop @keydown.stop @keydown.esc.prevent="escape">
    <button ref="trigger" type="button" class="card-more-btn" :data-menu-toggle="id"
      aria-label="更多操作" title="更多操作" aria-haspopup="menu" :aria-expanded="open"
      @click="emit('toggle')">···</button>
    <div v-if="open" ref="menu" popover="manual" class="card-action-menu open" role="menu"
      :data-menu-for="id" @keydown.down.prevent="move(1)" @keydown.up.prevent="move(-1)"
      @keydown.tab="escape">
      <button type="button" class="card-action-item" role="menuitem" data-task-action="edit"
        :data-task-id="id" :disabled="busy" @click="emit('edit')">编辑</button>
      <button type="button" class="card-action-item" role="menuitem" data-task-action="toggle-nsfw"
        :data-task-id="id" :disabled="busy" :aria-busy="busy" @click="emit('rating')">{{ busy ? '正在保存…' : rated ? 'SFW' : 'NSFW' }}</button>
      <button type="button" class="card-action-item danger" role="menuitem" data-task-action="delete"
        :data-task-id="id" :disabled="busy" @click="emit('delete')">删除</button>
    </div>
  </div>
</template>

<style scoped>
.card-more-wrap { flex: none; margin-left: auto }
html[data-theme="light"] .card-more-wrap {
  --panel: #fff; --subtle: #f4f7f4; --ink: #18241f; --muted: #69756e;
  --accent: #087e60; --danger: #c95743; --selected: rgba(8,126,96,.08);
}
.card-more-btn {
  box-sizing: border-box; width: 28px; height: 24px; padding: 0; border-radius: 6px;
  border: .5px solid var(--line-strong,var(--line)); background: var(--subtle); color: var(--muted);
}
.card-more-btn:hover,.card-more-btn[aria-expanded=true] {
  border-color: var(--accent); color: var(--accent);
  background: var(--selected,rgba(117,199,171,.09));
}
.card-action-menu {
  box-sizing: border-box; margin: 0; min-width: 152px; padding: 5px; gap: 2px; border-radius: 10px;
  background: var(--panel); border: .5px solid var(--line-strong,var(--line));
  box-shadow: var(--vf-shadow-card-hover,0 3px 8px #0001),0 12px 28px rgba(0,0,0,.22);
}
.card-action-menu:popover-open { position: fixed }
.card-action-item { color: var(--ink); line-height: 19px; border-radius: 6px }
.card-action-item:hover,.card-action-item:focus-visible { color: var(--accent); background: var(--subtle) }
.card-action-item.danger { color: var(--danger) }
</style>
