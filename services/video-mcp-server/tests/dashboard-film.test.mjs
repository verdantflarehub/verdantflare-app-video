import assert from 'node:assert/strict'
import test from 'node:test'
import {checkOrderFilm,readOrderFilm} from '../frontend/src/wujie.ts'

test('order playback requires the fixed task version and a verified dashboard download', async t => {
  const handle = '00000000-0000-4000-8000-000000000001'
  const path = '/studio/dashboards/'+handle+'/content/'+handle
  const data = new TextEncoder().encode('movie')
  const sha256 = Buffer.from(await crypto.subtle.digest('SHA-256',data)).toString('hex')
  const task = {project_id:'01900000-0000-7000-8000-000000000000',video_task_id:'video_task_'+'1'.repeat(32),
    artifact_id:'vfa1_01900000-0000-7000-8000-000000000001',media:{size:5,sha256}}
  let role, patch = {}, body = 'movie', reads = 0, mime = 'video/mp4'
  const oldFetch = globalThis.fetch, host = globalThis.$wujie
  t.after(()=>{globalThis.fetch=oldFetch;globalThis.$wujie=host})
  globalThis.$wujie = {props:{dashboardHost:{},appSDK:{capabilities:{async call(name, args){
    assert.equal(name,'artifact.read')
    assert.deepEqual(args,{mode:'download',project_id:task.project_id,video_task_id:task.video_task_id,artifact_id:task.artifact_id,...(role?{video_role:role}:{})})
    return {status:'hit',artifact_id:task.artifact_id,mime:'video/mp4',size:5,sha256,content_path:path,...patch}
  }}}}}
  globalThis.fetch = async (url,init)=>{
    assert.equal(url,path)
    assert.equal(init.redirect,'error')
    assert.equal(init.cache,'no-store')
    reads++
    return new Response(body,{headers:{'content-type':mime,'content-length':'5'}})
  }
  assert.equal(await (await readOrderFilm(task)).text(),'movie')
  for (role of ['original','corrected']) assert.equal(await (await readOrderFilm(task,role)).text(),'movie')
  role=undefined
  task.video_task_id='vec-20261226000000-0001'
  assert.equal(await (await readOrderFilm(task)).text(),'movie')
  await assert.rejects(readOrderFilm(task,'original'),/权限/)
  task.video_task_id='tela-20261226000000-0001'
  assert.equal(await (await readOrderFilm(task)).text(),'movie')
  await assert.rejects(readOrderFilm(task,'corrected'),/权限/)
  for (patch of [{artifact_id:'art_private'},{content_path:'https://example.invalid/'+path},{sha256:'a'.repeat(64)},{size:9}])
    await assert.rejects(readOrderFilm(task),/回执/)
  assert.equal(reads,5)
  patch={mime:'video/webm'}
  await assert.rejects(readOrderFilm(task),/回执/)
  task.video_task_id='video_task_'+'1'.repeat(32)
  role='original'
  await assert.rejects(readOrderFilm(task,'original'),/回执/)
  role=undefined
  assert.equal(reads,5)
  await assert.rejects(readOrderFilm(task),/不可用/)
  mime='video/webm'
  assert.equal(await (await readOrderFilm(task)).text(),'movie')
  mime='video/mp4'
  patch={}
  body='other'
  await assert.rejects(readOrderFilm(task),/校验/)
  body='tiny'
  await assert.rejects(readOrderFilm(task),/长度/)
  const videoHost=globalThis.$wujie
  globalThis.$wujie=undefined
  await assert.rejects(readOrderFilm(task),/权限/)
  assert.equal(reads,9)
  globalThis.$wujie = videoHost
  body='movie'
  for (const prefix of ['vls','hcs','hmt']) {
    task.video_task_id=prefix+'-20261226000000-0001'
    assert.equal(await (await readOrderFilm(task)).text(),'movie')
    await assert.rejects(readOrderFilm(task,'original'),/权限/)
    await assert.rejects(readOrderFilm(task,'corrected'),/权限/)
  }
  assert.equal(reads,12)
  globalThis.$wujie.props.appSDK.capabilities.call = async (name,args) => {
    assert.equal(name,'artifact.read')
    assert.deepEqual(args,{mode:'metadata',project_id:task.project_id,video_task_id:task.video_task_id,artifact_id:task.artifact_id})
    return {status:'hit',artifact_id:task.artifact_id,mime:'video/mp4',size:5,sha256,...patch}
  }
  patch={}
  await checkOrderFilm(task,'video/mp4')
  for (patch of [{status:'miss'},{artifact_id:'other'},{mime:'video/webm'},{size:6},{sha256:'0'.repeat(64)}])
    await assert.rejects(checkOrderFilm(task,'video/mp4'),/不一致/)
  assert.equal(reads,12)
})
