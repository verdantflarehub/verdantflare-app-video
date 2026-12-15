import { createApp } from 'vue'
import { createPinia } from 'pinia'
import App from './App.vue'
import { extractThemeMode, getWujieHost, type StudioAppSDK } from './wujie'
import '../dashboard.css'
import '../studio-theme.css'
import './theme/market.css'

const { isWujie, appSDK } = getWujieHost()
if (isWujie && appSDK) {
  document.documentElement.dataset.embedded = 'true'
  document.documentElement.dataset.theme = extractThemeMode(appSDK.theme?.get?.())
  ;(globalThis as unknown as { studioAppSDK?: StudioAppSDK }).studioAppSDK = appSDK
}

createApp(App).use(createPinia()).mount('#app')
