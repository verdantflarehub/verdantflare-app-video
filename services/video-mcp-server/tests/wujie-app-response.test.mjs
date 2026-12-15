import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import test from 'node:test';
import vm from 'node:vm';

const requireFromFrontend = createRequire(new URL('../frontend/package.json', import.meta.url));
const ts = requireFromFrontend('typescript');

function loadWujieModule(globalProps) {
  const src = readFileSync(new URL('../frontend/src/wujie.ts', import.meta.url), 'utf8');
  const transpiled = ts.transpileModule(src, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  }).outputText;
  const exportsObj = {};
  const moduleObj = { exports: exportsObj };
  const ctx = vm.createContext({
    exports: exportsObj,
    module: moduleObj,
    $wujie: { props: globalProps },
    atob: (b64) => Buffer.from(b64, 'base64').toString('binary'),
    Blob,
    ArrayBuffer,
    Uint8Array,
    URLSearchParams,
  });
  ctx.globalThis = ctx;
  vm.runInContext(transpiled, ctx);
  return moduleObj.exports;
}

test('apiRequest unwraps Studio standard AppResponse { status, data, requestId } without json property', async () => {
  const calls = [];
  const mod = loadWujieModule({
    dashboardHost: { ready() {}, resize() {} },
    appSDK: {
      app: {
        async request(input) {
          calls.push(input);
          if (input.path === '/api/dashboard/query') {
            return {
              status: 200,
              data: { tasks: [{ video_task_id: 'video_task_real_01' }], total: 1 },
              requestId: 'req-studio-200',
            };
          }
          return {
            status: 403,
            data: { code: 'PERMISSION_DENIED', error: 'cross_org_denied' },
            requestId: 'req-studio-403',
          };
        },
      },
    },
  });

  const ok = await mod.fetchDashboardData(
    { page: 1, page_size: 24, channel: 'all', project_id: 'all', status: 'all', q: '' },
    '',
    '',
  );
  assert.deepEqual(ok, { tasks: [{ video_task_id: 'video_task_real_01' }], total: 1 });
  assert.equal(calls[0].method, 'POST');
  assert.equal(calls[0].path, '/api/dashboard/query');

  await assert.rejects(
    () => mod.apiRequest({ method: 'GET', path: '/api/tasks/other' }),
    (err) => err.status === 403 && err.code === 'PERMISSION_DENIED' && /cross_org_denied/.test(err.message),
  );
});
