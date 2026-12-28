export type ThemeMode = 'dark' | 'light';
export type WorkspaceTab = 'setup' | 'run' | 'review' | 'takedown';

export type RunPreset = 'balanced' | 'high_recall';
export type ReferenceKind = 'logo' | 'product' | 'booth' | 'headshot';
export type TriageDecision = 'approved' | 'rejected' | 'needs_review';
export type ExportLinkMode = 'clone' | 'symlink';

interface PresetDescriptor {
  id: RunPreset;
  label: string;
  description: string;
  hours_per_1k: number;
  requires_orpo_adapter: boolean;
}

export interface HealthResponse {
  presets: PresetDescriptor[];
  default_preset: RunPreset;
  ok: boolean;
  repo_root: string;
  python_version: string;
  active_run_id: string | null;
  siglip_available: boolean;
  qwen4b_available: boolean;
  qwen9b_available: boolean;
  orpo_v2_available: boolean;
  ocr_binary_available: boolean;
  low_power_mode: boolean;
}

export interface ReferenceAsset {
  logo_text?: string;
  source_sha256?: string;
  kind: ReferenceKind;
  file: string;
  sha256: string;
  original_filename: string;
  preview_url: string;
}

interface SponsorEntry {
  name: string;
  aliases: string[];
  products: string[];
  opt_out: boolean;
}

export interface EventContextDraft {
  draft_id: string;
  event: string;
  album_dir: string;
  sponsors: SponsorEntry[];
  host_names: string[];
  event_facts: string[];
  generic_ocr_stop: string[];
  project_mappings: Record<string, string>;
  partner_display_mappings: Record<string, string>;
  event_stations: string[];
  references: (Omit<ReferenceAsset, 'logo_text' | 'source_sha256'> & { name: string })[];
}

export interface DraftResponse {
  draft_id: string;
}

export interface ParseTextResponse {
  sponsors: string[];
  name_equivalents: Record<string, string>;
  skipped_lines: string[];
}

export interface UploadLogosResponse {
  draft_id: string;
  assets: ReferenceAsset[];
  errors: string[];
}

interface LintIssue {
  severity: 'error' | 'warning' | 'info';
  code: string;
  message: string;
  suggestion: string | null;
}

export interface LintResponse {
  ready: boolean;
  photo_count: number;
  estimated_minutes: number;
  preset_rates_hours_per_1k: Record<RunPreset, number>;
  low_power_mode: boolean;
  issues: LintIssue[];
  context_preview: Record<string, unknown>;
}

export interface PickFolderResponse {
  path: string | null;
  cancelled: boolean;
}

export interface ModelSetupStatus {
  status: 'idle' | 'running' | 'complete' | 'failed';
  message: string;
  current_step: string | null;
  error: string | null;
}

export interface QwenExtractRequest {
  raw_notes: string;
  event_name?: string;
}

export interface QwenExtractResponse {
  sponsors: string[];
  name_equivalents: Record<string, string>;
  product_mappings: Record<string, string>;
  host_names: string[];
  event_facts: string[];
  generic_ocr_stop: string[];
  raw_warnings: string[];
}

export interface CreateRunRequest {
  draft: EventContextDraft;
  preset: RunPreset;
  run_name?: string;
  enable_rep_face_rescue?: boolean;
  named_only?: boolean;
}

export interface StageState {
  stage: string;
  status: 'pending' | 'running' | 'complete' | 'failed_or_interrupted' | 'failed' | 'unknown';
  pid?: number;
  returncode?: number;
  seconds?: number;
}

export interface RunSummary {
  run_id: string;
  display_label: string;
  event: string;
  source: 'managed' | 'results';
  status: 'running' | 'complete' | 'failed' | 'cancelled' | 'idle';
  created_at: string | null;
  manifest_path: string;
  has_manifest: boolean;
  album_size: number;
  auto_count: number;
  review_count: number;
  rejected_count: number;
  unique_stacks: number | null;
}

export interface RunDetail extends RunSummary {
  stages: StageState[];
  log_tail: string;
  error: string | null;
  preset: string | null;
  album_dir: string | null;
}

export interface RunStreamEvent extends Pick<RunDetail, 'status' | 'stages' | 'log_tail' | 'has_manifest' | 'error'> {
  updated_at: string;
}

export interface TriageOverride {
  decision: TriageDecision;
  folder: string | null;
  note: string | null;
  updated_at: string;
}

export interface PhotoItem {
  id: string;
  file: string;
  filename: string;
  file_exists: boolean;
  stage1_rank: number | null;
  crop_source: string | null;
  tier: string;
  route: 'sponsor' | 'rep_face_match' | 'every_sponsor' | 'uncertain' | 'none' | 'sponsor_incidental'
    | 'stage1_filtered' | 'stage2_skipped' | 'verified_none' | 'emeans_merch_rescue'
    | 'safety_floor_override' | 'invalid' | 'filtered' | 'burst_only' | 'unknown' | null;
  folder: string | null;
  primary_sponsors: string[];
  primary_scores?: Record<string, number>;
  product_match_z?: number | null;
  product_warning?: {
    reason: 'mark_and_code' | 'same_code_only';
    disputed_owner: string;
    possible_brand: string;
    code: string;
  } | null;
  also_check?: {
    sponsor: string;
    z: number;
    cos?: number;
    crop?: number[] | null;
    reason?: string;
  }[] | null;
  review_reason?: string | null;
  secondary_sponsors: string[];
  evidence: string | null;
  confidence: string | null;
  corroborated: boolean;
  meta_prob: number | null;
  meta_source: string | null;
  exemplar_promoted?: boolean;
  rep_face_sim: number | null;
  rep_face_anchors: string[] | null;
  override_used: boolean;
  host_guard_triggered: boolean;
  off_list_rejected: boolean;
  vgr_used: boolean;
  vgr_candidate: string | null;
  escalated: boolean;
  review_stack_id: string | null;
  review_stack_representative: boolean | null;
  effective_tier: 'auto_attributed' | 'needs_review' | 'rejected';
  effective_folder: string;
  effective_sponsors: string[];
  override: TriageOverride | null;
  thumb_url: string;
  full_url: string;
}

export interface ManifestResponse {
  run_id: string;
  event: string;
  schema: string;
  album_size: number;
  shortlist_count: number;
  fusion_mode: string | null;
  meta_model_name: string | null;
  meta_thresholds: Record<string, number> | null;
  needs_review_unique_stacks: number | null;
  sponsors: string[];
  items: PhotoItem[];
  counts: {
    auto_attributed: number;
    needs_review: number;
    approved: number;
    rejected: number;
    total: number;
  };
  stack_sizes: Record<string, number>;
}

export interface OverrideRequest {
  decision: TriageDecision;
  folder?: string | null;
  note?: string | null;
}

export interface OverridePatch extends OverrideRequest {
  photo_id: string;
}

interface SponsorCoverageRow {
  sponsor: string;
  approved: number;
  pending: number;
  rejected: number;
  total: number;
  missing: boolean;
}

interface ExportPrivacySummary {
  sessions: number;
  confirmed_excluded: number;
  applied_excluded_photo_ids: string[];
  flagged_unapplied_photo_ids: string[];
  unreadable_sessions: number;
  unresolved_candidates: number;
  unresolved_photo_ids: string[];
  unprocessed_people: number;
}

export interface ExportReadiness {
  run_id: string;
  coverage: SponsorCoverageRow[];
  missing_count: number;
  ready_count: number;
  review_count: number;
  held_ready: number;
  held_review: number;
  privacy: ExportPrivacySummary;
}

export interface ExportRequest {
  export_dir: string;
  link_mode: ExportLinkMode;
  include_needs_review: boolean;
  hold_unresolved_takedowns: boolean;
  ignore_unreadable_sessions?: boolean;
}

export interface ExportResponse {
  export_dir: string;
  link_mode: ExportLinkMode;
  links_created: number;
  auto_count: number;
  review_count: number;
  held_unresolved?: number;
}

export type TakedownDecision = 'pending' | 'flagged' | 'dismissed';
export type TakedownSourceKind = 'album' | 'run';
export type TakedownActionMode =
  | 'exclude_from_run'
  | 'export_flagged_list'
  | 'export_clean_album'
  | 'quarantine_move';

export interface TakedownFace {
  face_id: string;
  bbox_norm: [number, number, number, number];
  det_score: number;
  crop_url: string;
  selected: boolean;
}

interface TakedownReference {
  ref_id: string;
  filename: string;
  faces: TakedownFace[];
}

export interface TakedownMatch {
  photo_id: string;
  filename: string;
  file: string;
  file_exists: boolean;
  similarity: number;
  face_bbox: [number, number, number, number];
  face_count: number;
  decision: TakedownDecision;
  thumb_url: string;
  full_url: string;
  face_crop_url: string | null;
}

export interface TakedownSession {
  session_id: string;
  person_label: string;
  source_kind: TakedownSourceKind;
  album_dir: string | null;
  run_id: string | null;
  status: 'idle' | 'scanning' | 'complete' | 'failed';
  scanned: number;
  total: number;
  cached_hits: number;
  error: string | null;
  references: TakedownReference[];
  matches: TakedownMatch[];
  counts: {
    pending: number;
    flagged: number;
    dismissed: number;
    total: number;
  };
}

export interface TakedownScanRequest {
  source_kind: TakedownSourceKind;
  album_dir?: string;
  run_id?: string;
  person_label?: string;
  expand_confirmed?: boolean;
}

export interface TakedownActionPlan {
  mode: TakedownActionMode;
  run_id: string | null;
  affected_count: number;
  flagged_count: number;
  revision: string;
}

export interface TakedownApplyRequest {
  revision?: string;
  mode: TakedownActionMode;
  export_dir?: string;
  link_mode?: ExportLinkMode;
  annotate_flagged?: boolean;
}

export interface TakedownApplyResponse {
  mode: TakedownActionMode;
  affected_count: number;
  output_path: string | null;
  run_id: string | null;
  message: string;
}

export interface TakedownBatchApplyRequest extends TakedownApplyRequest {
  session_ids: string[];
}

export interface TakedownRestoreQuarantineResponse {
  restored_count: number;
  quarantine_dir: string;
  message: string;
}
