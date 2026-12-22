import type {
  BatchOverrideRequest,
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
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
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
        } else {
          detail = raw.slice(0, 300);
        }
      } catch {
        detail = raw.slice(0, 300);
      }
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export function createDraft(): Promise<DraftResponse> {
  return requestJson<DraftResponse>('/api/intake/draft', { method: 'POST' });
}

export function parseSponsorText(rawText: string): Promise<ParseTextResponse> {
  return requestJson<ParseTextResponse>('/api/intake/parse-text', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ raw_text: rawText }),
  });
}

export function uploadLogos(
  draftId: string,
  kind: ReferenceKind,
  files: File[],
): Promise<UploadLogosResponse> {
  const form = new FormData();
  form.append('draft_id', draftId);
  form.append('kind', kind);
  for (const file of files) {
    form.append('files', file);
  }
  return requestJson<UploadLogosResponse>('/api/intake/upload-logos', {
    method: 'POST',
    body: form,
  });
}

export function lintIntake(draft: EventContextDraft, preset?: RunPreset): Promise<LintResponse> {
  return requestJson<LintResponse>('/api/intake/lint', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(preset ? { draft, preset } : { draft }),
  });
}

export function pickFolder(prompt?: string): Promise<PickFolderResponse> {
  return requestJson<PickFolderResponse>('/api/system/pick-folder', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(prompt ? { prompt } : {}),
  });
}

export function getModelSetupStatus(): Promise<ModelSetupStatus> {
  return requestJson<ModelSetupStatus>('/api/system/setup-models');
}

export function startModelSetup(includeOptional9b = false): Promise<ModelSetupStatus> {
  return requestJson<ModelSetupStatus>('/api/system/setup-models', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ include_9b: includeOptional9b }),
  });
}

export function extractWithQwen(req: QwenExtractRequest): Promise<QwenExtractResponse> {
  return requestJson<QwenExtractResponse>('/api/intake/extract-qwen', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
}

export function listRuns(): Promise<RunSummary[]> {
  return requestJson<RunSummary[]>('/api/runs');
}

export function createRun(req: CreateRunRequest): Promise<RunDetail> {
  return requestJson<RunDetail>('/api/runs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
}

export function getRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`);
}

export function cancelRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
    method: 'POST',
  });
}

export function subscribeRunStream(
  runId: string,
  onEvent: (event: RunStreamEvent) => void,
  onError?: (err: Event) => void,
): EventSource {
  const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
  source.onmessage = (msg) => {
    try {
      const parsed = JSON.parse(msg.data) as RunStreamEvent;
      onEvent(parsed);
    } catch {
      // Ignore malformed SSE heartbeats.
    }
  };
  if (onError) {
    source.onerror = onError;
  }
  return source;
}

export function getManifest(runId: string): Promise<ManifestResponse> {
  return requestJson<ManifestResponse>(`/api/runs/${encodeURIComponent(runId)}/manifest`);
}

export function saveOverride(
  runId: string,
  photoId: string,
  req: OverrideRequest,
): Promise<{ photo_id: string; override: TriageOverride }> {
  return requestJson<{ photo_id: string; override: TriageOverride }>(
    `/api/runs/${encodeURIComponent(runId)}/overrides/${encodeURIComponent(photoId)}`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    },
  );
}

export function saveBatchOverrides(
  runId: string,
  req: BatchOverrideRequest,
): Promise<{ updated: number }> {
  return requestJson<{ updated: number }>(
    `/api/runs/${encodeURIComponent(runId)}/overrides/batch`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    },
  );
}

export function getExportReadiness(runId: string): Promise<ExportReadiness> {
  return requestJson<ExportReadiness>(`/api/runs/${encodeURIComponent(runId)}/export-readiness`);
}

export function coverageCsvUrl(runId: string): string {
  return `/api/runs/${encodeURIComponent(runId)}/coverage.csv`;
}

export function exportRun(runId: string, req: ExportRequest): Promise<ExportResponse> {
  return requestJson<ExportResponse>(`/api/runs/${encodeURIComponent(runId)}/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
}

export function createTakedownSession(personLabel?: string): Promise<TakedownSession> {
  return requestJson<TakedownSession>('/api/takedown/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(personLabel ? { person_label: personLabel } : {}),
  });
}

export function getTakedownSession(sessionId: string): Promise<TakedownSession> {
  return requestJson<TakedownSession>(`/api/takedown/sessions/${encodeURIComponent(sessionId)}`);
}

export function uploadTakedownReferences(sessionId: string, files: File[]): Promise<TakedownSession> {
  const form = new FormData();
  for (const file of files) {
    form.append('files', file);
  }
  return requestJson<TakedownSession>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}/references`,
    { method: 'POST', body: form },
  );
}

export function toggleTakedownFace(
  sessionId: string,
  faceId: string,
  selected: boolean,
): Promise<TakedownSession> {
  return requestJson<TakedownSession>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}/references/${encodeURIComponent(faceId)}`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ selected }),
    },
  );
}

export function deleteTakedownReference(sessionId: string, refId: string): Promise<TakedownSession> {
  return requestJson<TakedownSession>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}/references/${encodeURIComponent(refId)}`,
    { method: 'DELETE' },
  );
}

export function startTakedownScan(
  sessionId: string,
  req: TakedownScanRequest,
): Promise<TakedownSession> {
  return requestJson<TakedownSession>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}/scan`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    },
  );
}

export function saveTakedownDecision(
  sessionId: string,
  photoId: string,
  decision: TakedownDecision,
): Promise<TakedownSession> {
  return requestJson<TakedownSession>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}/matches/${encodeURIComponent(photoId)}`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decision }),
    },
  );
}

export function saveTakedownBatchDecisions(
  sessionId: string,
  photoIds: string[],
  decision: TakedownDecision,
): Promise<TakedownSession> {
  return requestJson<TakedownSession>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}/matches/batch`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ photo_ids: photoIds, decision }),
    },
  );
}

export function applyTakedownAction(
  sessionId: string,
  req: TakedownApplyRequest,
): Promise<TakedownApplyResponse> {
  return requestJson<TakedownApplyResponse>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}/actions/apply`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    },
  );
}

export function clearTakedownCache(): Promise<{ cleared: number }> {
  return requestJson<{ cleared: number }>('/api/takedown/cache', { method: 'DELETE' });
}

export function listTakedownSessions(): Promise<TakedownSession[]> {
  return requestJson<TakedownSession[]>('/api/takedown/sessions');
}

export function deleteTakedownSession(sessionId: string): Promise<{ deleted: boolean }> {
  return requestJson<{ deleted: boolean }>(
    `/api/takedown/sessions/${encodeURIComponent(sessionId)}`,
    { method: 'DELETE' },
  );
}

export function applyTakedownBatchAction(
  req: TakedownBatchApplyRequest,
): Promise<TakedownApplyResponse> {
  return requestJson<TakedownApplyResponse>('/api/takedown/batch/apply', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
}

export function restoreTakedownQuarantine(
  quarantineDir: string,
): Promise<TakedownRestoreQuarantineResponse> {
  return requestJson<TakedownRestoreQuarantineResponse>('/api/takedown/quarantine/restore', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ quarantine_dir: quarantineDir }),
  });
}
