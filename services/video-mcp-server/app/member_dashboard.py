"""Higgsfield member pages: project-authorized operations, no management proxy."""
import io
import json
import threading

import httpx
from PIL import Image, ImageOps
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from . import titles
from .artifacts import ArtifactError, ArtifactNotFound
from .content_rating import include_nsfw_from_headers
from .dashboard import Submission, bind_dashboard_references
from .image_source import import_station
from .imports import UUID7
from .channel_errors import ChannelError
from .tasks import TaskConflict, TaskNotFound


class MemberError(Exception):
    def __init__(self, code, status=409):
        self.code, self.status = code, status


class MemberDashboard:
    def __init__(self, dashboard):
        self.dashboard = dashboard
        self.executor = dashboard.executor
        self.adapter = self.executor.higgsfield
        self.lock = threading.RLock()

    def identity(self, project, attempt):
        self.adapter.authorize(project)
        if not isinstance(attempt, str) or not 1 <= len(attempt) <= 128:
            raise ValueError('invalid_attempt')

    def record(self, task):
        record = self.executor.tasks.get(task)
        if record.service != 'higgsfield':
            raise TaskNotFound('not_found')
        self.adapter.authorize_record(record)
        return record

    def bind_asset(self, project, fixed, kind):
        if (not isinstance(project, str) or not UUID7.fullmatch(project)
                or not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:])
                or kind not in ("image", "video")):
            raise ValueError("invalid_reference")
        receipt = import_station(self.executor, lambda _, pid: self.adapter.authorize(pid),
            project_id=project, image_task_id=None, source_content_ref=None, artifact_id=fixed,
            filename=None, size=None, sha256=None, purpose="member_reference",
            idempotency_key="member/" + fixed, expected_kind=kind,
            max_bytes=(10 if kind == "image" else 128) << 20)
        if receipt.get("status") != "committed" or receipt.get("artifact_id") != fixed:
            raise ValueError("invalid_reference")
        return receipt

    def normalize(self, body):
        inputs = Submission.model_validate(body)
        if inputs.route != 'higgsfield' or not inputs.model:
            raise ValueError('higgsfield_model_required')
        if inputs.quality_profile is not None or inputs.postprocess is not None or inputs.workflow_params is not None:
            raise ValueError('unsupported_higgsfield_parameter')
        # This rejected supplier combination remains unavailable in the webpage.
        if inputs.model == 'grok_video_v15_lite' and inputs.references.images:
            raise MemberError('image_to_video_not_verified')
        inputs = Submission.model_validate(bind_dashboard_references(self.executor, inputs.model_dump()))
        values = inputs.model_dump(exclude={'title', 'idempotency_key', 'route', 'quality_profile', 'postprocess', 'channel_account_id', 'workflow_params'})
        request, digest = self.adapter.normalize(**values)
        return inputs, request, digest

    def preflight(self, body):
        # Authorize before resolving any referenced content.
        self.identity(body.get('project_id'), body.get('idempotency_key'))
        self.executor.require_channel('higgsfield', Submission.model_validate(body).model)
        inputs, request, digest = self.normalize(body)
        if not self.adapter.enabled or not self.adapter.configured():
            raise MemberError('higgsfield_not_configured')
        quote = self.adapter.quote(request)
        if type(quote.get('can_submit')) is not bool or not quote.get('expires_at'):
            raise MemberError('quote_admission_unavailable', 503)
        value = {'input_digest': digest, 'quoted_credits': quote['credits'],
                 **{k:quote[k] for k in ('can_submit','blocked_reason','observed_at','expires_at')}}
        return value

    def create(self, body):
        self.identity(body.get('project_id'), body.get('idempotency_key'))
        if not self.executor.tasks.find_idempotency(body['project_id'], body['idempotency_key']):
            self.executor.require_channel('higgsfield', Submission.model_validate(body).model)
        inputs, request, digest = self.normalize(body)
        with self.lock, self.executor.tasks.exclusive():
            old = self.executor.tasks.find_idempotency(inputs.project_id, inputs.idempotency_key)
            if old:
                self.record(old.video_task_id)
                if old.input_digest != digest:
                    raise TaskConflict('idempotency_conflict')
                record = old
            else:
                self.executor.require_channel('higgsfield', inputs.model)
                title = titles.validate_title(inputs.title) if inputs.title else None
                marker = titles.PROVIDED_TITLE.set(title)
                try:
                    record = self.adapter.generate(idempotency_key=inputs.idempotency_key,
                        **inputs.model_dump(exclude={'title','idempotency_key','route','quality_profile','postprocess','channel_account_id','workflow_params'}))
                finally:
                    titles.PROVIDED_TITLE.reset(marker)
        # Rating projection may initialize WAL on a second connection. Commit
        # the identity transaction before reading the public representation.
        return self.dashboard._public_task(record, self.executor.tasks)

    def dispatch(self, action, request, body):
        self.adapter.authorize_member()
        query = request.query_params
        if action == 'capabilities':
            values = [value for value in self.executor.capabilities()['routes'] if value['route'] == 'higgsfield']
            for value in values:
                if value['model'] == 'grok_video_v15_lite':
                    value['modes'] = ['text_to_video']
                    value['unavailable_modes'] = {'image_to_video':'media_contract_mismatch'}
            return {'routes':values}
        if action == 'projects':
            params = {'require_write':True, 'limit':50}
            if query.get('cursor'):
                params['cursor'] = query['cursor']
            value = self.adapter.project_request('list', params)
            return {'items':[{k:p[k] for k in ('project_id','name')} for p in value['items']],
                    'next_cursor':value.get('next_cursor','')}
        tasks_store, artifacts_store, ratings_store = self.dashboard._stores(request)
        include_nsfw = include_nsfw_from_headers(request.headers)
        if action == 'assets/bind':
            if set(body) != {'project_id', 'artifact_id', 'kind'}:
                raise ValueError('invalid_reference')
            receipt = self.bind_asset(body['project_id'], body['artifact_id'], body['kind'])
            return {'artifact_id': receipt['artifact_id'], 'sha256': receipt['sha256']}
        if action == 'assets' or action.startswith('assets/') and action.endswith('/thumbnail'):
            project = query.get('project_id')
            self.adapter.authorize(project)
            selected = None if action == 'assets' else action.split('/')[1]
            items = []
            for fixed, native, meta in self.executor.imports.member_assets(project, selected):
                if not include_nsfw and (ratings_store.is_nsfw(native) or ratings_store.is_nsfw(fixed)):
                    continue
                try:
                    item = artifacts_store.get(native, project)
                except (ArtifactError, ValueError):
                    continue
                if (item.media_type not in ('image/png','image/jpeg','image/webp','video/mp4')
                        or item.sha256 != meta['sha256'] or item.size != meta['size'] or item.media_type != meta['media_type']):
                    continue
                if selected:
                    if not item.media_type.startswith('image/'):
                        raise MemberError('not_found', 404)
                    verified = self.bind_asset(project, fixed, 'image')
                    if verified['artifact']['artifact_id'] != native:
                        raise MemberError('not_found', 404)
                    buf = io.BytesIO()
                    with Image.open(artifacts_store.content_path(item)) as image:
                        if image.width * image.height > 50_000_000:
                            raise ValueError('unsupported_image_size')
                        image.thumbnail((320, 320))
                        ImageOps.exif_transpose(image).convert('RGB').save(buf, 'JPEG', quality=82)
                    self.adapter.authorize(project)
                    return Response(buf.getvalue(), media_type='image/jpeg',
                                    headers={'Cache-Control':'private, no-store'})
                items.append(dict(artifact_id=fixed, filename=item.filename, media_type=item.media_type,
                                  size=item.size, sha256=item.sha256, created_at=item.model_dump()['created_at']))
            if selected:
                raise MemberError('not_found', 404)
            return {'items': sorted(items, key=lambda a:a['created_at'], reverse=True)}
        if action == 'preflight':
            return self.preflight(body)
        if action == 'attempt':
            self.identity(body.get('project_id'), body.get('idempotency_key'))
            record = tasks_store.find_idempotency(body['project_id'], body['idempotency_key'])
            if not record:
                return {'state':'not_found'}
            self.record(record.video_task_id)
            if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
                return {'state':'not_found'}
            return {'state':'found', 'task':self.dashboard._public_task(record, tasks_store)}
        if action == 'tasks' and request.method == 'POST':
            return self.create(body)
        if action == 'tasks':
            items = []
            for record in self.dashboard.records(tasks_store):
                if record.service != 'higgsfield':
                    continue
                if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
                    continue
                try:
                    self.adapter.authorize_record(record)
                except PermissionError:
                    continue
                items.append({
                    **self.dashboard._public_task(record, tasks_store),
                    'task_id': record.video_task_id,
                    **tasks_store.record_ui_fields(record, ratings_store, can_write=True),
                })
            return {'tasks':items}
        parts = action.split('/')
        if len(parts) in {2,3} and parts[0] == 'tasks':
            record = self.record(parts[1])
            if not include_nsfw and tasks_store.is_record_nsfw(record, ratings_store):
                raise TaskNotFound('not_found')
            if len(parts) == 2:
                value = self.dashboard.detail(record.video_task_id, request)
                value['billing'] = {'quoted_credits':(record.provider_state or {}).get('quoted_credits'),
                                    'provider_charge':None, 'reconciliation_status':'unreconciled'}
                return value
            if parts[2] == 'content':
                raise MemberError('artifact_id_required', 410)
            if parts[2] == 'receipt':
                from .artifact_output import source, validate_media
                from .native_orders import fixed_result
                if record.status != 'succeeded' or not (record.provider_state or {}).get('content_ref'):
                    raise MemberError('result_not_ready')
                validate_media(record.media)
                result = fixed_result(self.executor, record)
                return dict(task_id=record.video_task_id, project_id=record.project_id,
                            artifact_id=result['artifact_id'], source=source(record),
                            sha256=record.media['sha256'], size=record.media['size'])
            if parts[2] == 'thumbnail':
                return self.dashboard.thumbnail(record.video_task_id, request)
            if parts[2] == 'result':
                # A pending result is a normal state, not an HTTP failure.
                self.adapter.status(record)
                return self.dashboard.detail(record.video_task_id, request)
        raise MemberError('not_found', 404)

    async def endpoint(self, request):
        try:
            if request.url.path.startswith('/api/higgsfield/imports/'):
                return JSONResponse({'error':'artifact_id_required'}, status_code=410, headers={'Cache-Control':'no-store'})
            raw = bytearray()
            if request.method == 'POST':
                async for chunk in request.stream():
                    raw.extend(chunk)
                    if len(raw) > 1024*1024:
                        raise MemberError('request_too_large', 413)
            body = json.loads(raw) if raw else {}
            if not isinstance(body, dict):
                raise ValueError('invalid_request')
            value = await run_in_threadpool(self.dispatch, request.url.path.split('/api/higgsfield/')[1], request, body)
            return value if isinstance(value, Response) else JSONResponse(value, headers={'Cache-Control':'no-store'})
        except ChannelError as error:
            status = error.http_status if type(error.http_status) is int and 400 <= error.http_status <= 599 else 400
            return JSONResponse({'error':error.public()}, status_code=status, headers={'Cache-Control':'no-store'})
        except MemberError as error:
            code, status = error.code, error.status
        except PermissionError:
            code, status = 'permission_denied', 403
        except (TaskNotFound, ArtifactNotFound):
            code, status = 'not_found', 404
        except TaskConflict:
            code, status = 'idempotency_conflict', 409
        except (ValidationError, ValueError, TypeError, KeyError):
            code, status = 'invalid_request', 400
        except httpx.HTTPStatusError as error:
            code, status = 'channel_unavailable', 503
            try:
                candidate = error.response.json().get('error')
                if candidate in {'authorization_required','account_budget_exceeded','account_concurrency_exceeded',
                                 'account_reconciliation_required','insufficient_credits','cost_not_allowed','quote_changed'}:
                    code = candidate
            except (ValueError, AttributeError):
                pass
        except (httpx.HTTPError, OSError, ArtifactError):
            code, status = 'channel_unavailable', 503
        return JSONResponse({'error':code}, status_code=status, headers={'Cache-Control':'no-store'})

    def routes(self):
        get = ('projects','capabilities','assets','assets/{asset_id:str}/thumbnail','tasks','tasks/{task_id:str}',
               'tasks/{task_id:str}/receipt','tasks/{task_id:str}/content','tasks/{task_id:str}/thumbnail')
        post = ('preflight','tasks','attempt','assets/bind','imports/prepare','imports/chunk','imports/status','imports/commit',
                'tasks/{task_id:str}/result')
        return [Route('/api/higgsfield/'+path, self.endpoint, methods=[method])
                for method, paths in [('GET',get),('POST',post)] for path in paths]
