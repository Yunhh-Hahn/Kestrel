import type {
  CreateRunRequest,
  DraftResponse,
  EventContextDraft,
  ExportReadiness,
  ExportRequest,
  ExportResponse,
  HealthResponse,
  LintResponse,
  ManifestResponse,
  ModelSetupStatus,
  OverridePatch,
  OverrideRequest,
  ParseTextResponse,
  PickFolderResponse,
  QwenExtractRequest,
  QwenExtractResponse,
  ReferenceKind,
  RunDetail,
  RunPreset,
  RunStreamEvent,
  RunSummary,
  StageState,
  TakedownActionPlan,
  TakedownApplyRequest,
  TakedownApplyResponse,
  TakedownBatchApplyRequest,
  TakedownDecision,
  TakedownRestoreQuarantineResponse,
  TakedownScanRequest,
  TakedownSession,
  TriageOverride,
  UploadLogosResponse,
} from './types';

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    const raw = await response.text().catch(() => '');
    if (raw) {
      try {
        const payload = JSON.parse(raw) as {
          detail?: string | Array<{ loc?: Array<string | number>; msg?: string }>;
          message?: string;
        };
        if (typeof payload.detail === 'string') {
          detail = payload.detail;
        } else if (Array.isArray(payload.detail)) {
          const parts = payload.detail
            .map((entry) => {
              const loc = Array.isArray(entry.loc) ? entry.loc.join('.') : '';
              return loc && entry.msg ? `${loc}: ${entry.msg}` : entry.msg || '';
            })
            .filter(Boolean);
          if (parts.length > 0) detail = parts.join('; ');
        } else if (typeof payload.message === 'string') {
          detail = payload.message;
        }
      } catch {
        // Keep the safe status message for unstructured server errors.
      }
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

function sendJson<T>(method: 'POST' | 'PUT', url: string, data: unknown): Promise<T> {
  return requestJson(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

function uploadFiles<T>(url: string, files: File[], fields: Record<string, string> = {}): Promise<T> {
  const form = new FormData();
  for (const [name, value] of Object.entries(fields)) form.append(name, value);
  for (const file of files) form.append('files', file);
  return requestJson(url, { method: 'POST', body: form });
}

function runUrl(runId: string) {
  return `/api/runs/${encodeURIComponent(runId)}`;
}

function sessionUrl(sessionId: string) {
  return `/api/takedown/sessions/${encodeURIComponent(sessionId)}`;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson('/api/health');
}

export function createDraft(): Promise<DraftResponse> {
  return requestJson('/api/intake/draft', { method: 'POST' });
}

export function parseSponsorText(rawText: string): Promise<ParseTextResponse> {
  return sendJson('POST', '/api/intake/parse-text', { raw_text: rawText });
}

export function uploadLogos(
  draftId: string,
  kind: ReferenceKind,
  files: File[],
  readLogoText: boolean,
): Promise<UploadLogosResponse> {
  return uploadFiles('/api/intake/upload-logos', files, { draft_id: draftId, kind, read_logo_text: String(readLogoText) });
}

export function lintIntake(draft: EventContextDraft, preset?: RunPreset): Promise<LintResponse> {
  return sendJson('POST', '/api/intake/lint', preset ? { draft, preset } : { draft });
}

export function pickFolder(prompt?: string): Promise<PickFolderResponse> {
  return sendJson('POST', '/api/system/pick-folder', prompt ? { prompt } : {});
}

export function getModelSetupStatus(): Promise<ModelSetupStatus> {
  return requestJson('/api/system/setup-models');
}

export function startModelSetup(): Promise<ModelSetupStatus> {
  return requestJson('/api/system/setup-models', { method: 'POST' });
}

export function extractWithQwen(req: QwenExtractRequest): Promise<QwenExtractResponse> {
  return sendJson('POST', '/api/intake/extract-qwen', req);
}

export function listRuns(): Promise<RunSummary[]> {
  return requestJson('/api/runs');
}

export function createRun(req: CreateRunRequest): Promise<RunDetail> {
  return sendJson('POST', '/api/runs', req);
}

export function getRun(runId: string): Promise<RunDetail> {
  return requestJson(runUrl(runId));
}

export function cancelRun(runId: string): Promise<RunDetail> {
  return requestJson(`${runUrl(runId)}/cancel`, { method: 'POST' });
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function parseStage(value: unknown): StageState | null {
  if (!isRecord(value) || typeof value.stage !== 'string' || typeof value.status !== 'string') return null;
  const stage: StageState = { stage: value.stage, status: 'unknown' };
  switch (value.status) {
    case 'pending': case 'running': case 'complete': case 'failed_or_interrupted': case 'failed':
      stage.status = value.status;
  }
  for (const key of ['pid', 'returncode', 'seconds'] as const) {
    const n = value[key];
    if (n === undefined) continue;
    if (typeof n !== 'number' || !Number.isFinite(n)) return null;
    stage[key] = n;
  }
  return stage;
}

function parseRunEvent(data: string): RunStreamEvent | null {
  let event: unknown;
  try {
    event = JSON.parse(data);
  } catch {
    return null;
  }
  if (!isRecord(event) || !Array.isArray(event.stages) || typeof event.log_tail !== 'string'
    || typeof event.has_manifest !== 'boolean' || typeof event.updated_at !== 'string'
    || (event.error !== null && typeof event.error !== 'string')) return null;
  const stages: StageState[] = [];
  for (const row of event.stages) {
    const stage = parseStage(row);
    if (!stage) return null;
    stages.push(stage);
  }
  switch (event.status) {
    case 'running': case 'complete': case 'failed': case 'cancelled': case 'idle':
      return { status: event.status, log_tail: event.log_tail, has_manifest: event.has_manifest,
        updated_at: event.updated_at, error: event.error, stages };
    default:
      return null;
  }
}

export function subscribeRunStream(
  runId: string,
  onEvent: (event: RunStreamEvent) => void,
  onError?: (err: Event) => void,
): EventSource {
  const source = new EventSource(`${runUrl(runId)}/stream`);
  source.onmessage = (msg) => {
    const event = parseRunEvent(msg.data);
    if (!event) {
      onError?.(new Event('invalid-message'));
      return;
    }
    try {
      onEvent(event);
    } catch (error) {
      console.error('Run update callback failed', error);
    }
  };
  if (onError) source.onerror = onError;
  return source;
}

export function getManifest(runId: string): Promise<ManifestResponse> {
  return requestJson(`${runUrl(runId)}/manifest`);
}

export function saveOverride(
  runId: string,
  photoId: string,
  req: OverrideRequest,
): Promise<{ photo_id: string; override: TriageOverride }> {
  return sendJson('PUT', `${runUrl(runId)}/overrides/${encodeURIComponent(photoId)}`, req);
}

export function saveTransaction(runId: string, patches: OverridePatch[]) {
  return sendJson<{ overrides: Record<string, TriageOverride> }>(
    'POST', `${runUrl(runId)}/overrides/transaction`, { patches },
  );
}

export function planTakedown(request: TakedownBatchApplyRequest) {
  return sendJson<TakedownActionPlan>('POST', '/api/takedown/batch/plan', request);
}

export function getExportReadiness(runId: string): Promise<ExportReadiness> {
  return requestJson(`${runUrl(runId)}/export-readiness`);
}

export function coverageCsvUrl(runId: string): string {
  return `${runUrl(runId)}/coverage.csv`;
}

export function exportRun(runId: string, req: ExportRequest): Promise<ExportResponse> {
  return sendJson('POST', `${runUrl(runId)}/export`, req);
}

export function createTakedownSession(personLabel?: string): Promise<TakedownSession> {
  return sendJson(
    'POST', '/api/takedown/sessions', personLabel ? { person_label: personLabel } : {},
  );
}

export function getTakedownSession(sessionId: string): Promise<TakedownSession> {
  return requestJson(sessionUrl(sessionId));
}

export function uploadTakedownReferences(sessionId: string, files: File[]): Promise<TakedownSession> {
  return uploadFiles(`${sessionUrl(sessionId)}/references`, files);
}

export function toggleTakedownFace(
  sessionId: string,
  faceId: string,
  selected: boolean,
): Promise<TakedownSession> {
  return sendJson(
    'PUT', `${sessionUrl(sessionId)}/references/${encodeURIComponent(faceId)}`, { selected },
  );
}

export function deleteTakedownReference(sessionId: string, refId: string): Promise<TakedownSession> {
  return requestJson(
    `${sessionUrl(sessionId)}/references/${encodeURIComponent(refId)}`,
    { method: 'DELETE' },
  );
}

export function startTakedownScan(
  sessionId: string,
  req: TakedownScanRequest,
): Promise<TakedownSession> {
  return sendJson('POST', `${sessionUrl(sessionId)}/scan`, req);
}

export function saveTakedownDecision(
  sessionId: string,
  photoId: string,
  decision: TakedownDecision,
): Promise<TakedownSession> {
  return sendJson(
    'PUT', `${sessionUrl(sessionId)}/matches/${encodeURIComponent(photoId)}`, { decision },
  );
}

export function saveTakedownBatchDecisions(
  sessionId: string,
  photoIds: string[],
  decision: TakedownDecision,
): Promise<TakedownSession> {
  return sendJson(
    'POST', `${sessionUrl(sessionId)}/matches/batch`, { photo_ids: photoIds, decision },
  );
}

export function applyTakedownAction(
  sessionId: string,
  req: TakedownApplyRequest,
): Promise<TakedownApplyResponse> {
  return sendJson('POST', `${sessionUrl(sessionId)}/actions/apply`, req);
}

export function clearTakedownCache(): Promise<{ cleared: number }> {
  return requestJson('/api/takedown/cache', { method: 'DELETE' });
}

export function listTakedownSessions(): Promise<TakedownSession[]> {
  return requestJson('/api/takedown/sessions');
}

export function deleteTakedownSession(sessionId: string): Promise<{ deleted: boolean }> {
  return requestJson(sessionUrl(sessionId), { method: 'DELETE' });
}

export function applyTakedownBatchAction(
  req: TakedownBatchApplyRequest,
): Promise<TakedownApplyResponse> {
  return sendJson('POST', '/api/takedown/batch/apply', req);
}

export function restoreTakedownQuarantine(
  quarantineDir: string,
): Promise<TakedownRestoreQuarantineResponse> {
  return sendJson(
    'POST', '/api/takedown/quarantine/restore', { quarantine_dir: quarantineDir },
  );
}
