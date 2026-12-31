import type {
  BaseTransitionType,
  CrossfaderCurve,
  CrossfaderSpeed,
  ExportStatusPayload,
  JobSummary,
  LiveDeckPayload,
  MasteringProfile,
  MixPlan,
  PlannerMode,
  PreviewItem,
  ProjectSummary,
  R3FilterReport,
  SampleFileInfo,
  SamplerEventSpec,
  StemPreset,
  TrackBEntryMode,
  TrackView,
  TransitionQCResult,
  TransitionSpec,
} from '../types/dijay';
import type { StageConfig, StageConfigResponse } from '../stage/types';
import { StageAudioEnvelope } from '../stage/envelope';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === 'string') {
        detail = data.detail;
      } else if (data.detail) {
        detail = JSON.stringify(data.detail);
      }
    } catch {
      const text = await res.text().catch(() => '');
      if (text) detail = text;
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function listProjects(): Promise<{ projects_dir: string; projects: ProjectSummary[] }> {
  return requestJson('/api/projects');
}

export function createProject(projectName: string): Promise<ProjectSummary> {
  return requestJson('/api/projects', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ project_name: projectName }),
  });
}

export type ArchiveMode = 'lite' | 'working' | 'full';

export interface ArchiveEstimate {
  project_name: string;
  modes: Record<ArchiveMode, { file_count: number; total_bytes: number }>;
}

export interface ArchiveImportResponse {
  import: {
    project_name: string;
    source_project_name: string | null;
    mode: string;
    files_extracted: number;
    total_bytes: number;
    overwrote: boolean;
    root: string;
  };
  project: ProjectSummary;
}

export function estimateProjectArchive(projectName: string): Promise<ArchiveEstimate> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/archive/estimate`);
}

export function getProjectExportArchiveUrl(projectName: string, mode: ArchiveMode): string {
  return `/api/projects/${encodeURIComponent(projectName)}/archive/export?mode=${encodeURIComponent(mode)}`;
}

export function startProjectExportJob(projectName: string, mode: ArchiveMode): Promise<JobSummary> {
  return requestJson(
    `/api/projects/${encodeURIComponent(projectName)}/archive/export/jobs?mode=${encodeURIComponent(mode)}`,
    { method: 'POST' },
  );
}

export function getProjectExportJobDownloadUrl(projectName: string, jobId: string): string {
  return `/api/projects/${encodeURIComponent(projectName)}/archive/export/jobs/${encodeURIComponent(jobId)}/download`;
}

export function deleteProject(projectName: string): Promise<{ deleted: boolean; project_name: string }> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}`, {
    method: 'DELETE',
  });
}

export interface PickLocalArchiveResponse {
  cancelled: boolean;
  path: string | null;
  file_name: string | null;
  size_bytes: number | null;
}

export function pickLocalArchive(): Promise<PickLocalArchiveResponse> {
  return requestJson('/api/projects/archive/pick-local', {
    method: 'POST',
  });
}

export function startLocalArchiveImportJob(payload: {
  archive_path: string;
  project_name?: string;
  overwrite?: boolean;
  auto_rename?: boolean;
}): Promise<JobSummary> {
  return requestJson('/api/projects/import-local/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function importProjectArchive(
  file: File,
  opts?: {
    projectName?: string;
    overwrite?: boolean;
    autoRename?: boolean;
    onProgress?: (info: { phase: 'uploading' | 'extracting'; loaded: number; total: number; pct: number }) => void;
  },
): Promise<ArchiveImportResponse> {
  const fd = new FormData();
  fd.append('file', file);
  if (opts?.projectName?.trim()) fd.append('project_name', opts.projectName.trim());
  fd.append('overwrite', String(Boolean(opts?.overwrite)));
  fd.append('auto_rename', String(Boolean(opts?.autoRename)));

  if (!opts?.onProgress) {
    return requestJson('/api/projects/import', {
      method: 'POST',
      body: fd,
    });
  }

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/projects/import');

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) {
        const pct = Math.min(99, Math.round((ev.loaded / ev.total) * 100));
        opts.onProgress?.({ phase: 'uploading', loaded: ev.loaded, total: ev.total, pct });
      }
    };

    xhr.upload.onload = () => {
      opts.onProgress?.({ phase: 'extracting', loaded: file.size, total: file.size, pct: 99 });
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as ArchiveImportResponse);
        } catch {
          reject(new Error('Invalid server response'));
        }
        return;
      }
      let detail = `${xhr.status} ${xhr.statusText}`;
      try {
        const data = JSON.parse(xhr.responseText) as { detail?: unknown };
        if (typeof data.detail === 'string') detail = data.detail;
        else if (data.detail) detail = JSON.stringify(data.detail);
      } catch {
        if (xhr.responseText) detail = xhr.responseText;
      }
      reject(new Error(detail));
    };

    xhr.onerror = () => reject(new Error('Network error during archive upload'));
    xhr.send(fd);
  });
}

export function listTracks(projectName: string): Promise<{ project_name: string; track_count: number; tracks: TrackView[] }> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/tracks`);
}

export function addTrackSources(
  projectName: string,
  payload: {
    sources: string[];
    cookies_from_browser?: string | null;
    force_apollo?: boolean;
    soft_declip?: boolean;
    audit?: boolean;
    decode?: boolean;
  },
): Promise<JobSummary> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/tracks`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function uploadTrackFiles(
  projectName: string,
  files: File[],
  opts: { force_apollo?: boolean; soft_declip?: boolean },
): Promise<JobSummary> {
  const fd = new FormData();
  for (const file of files) {
    fd.append('files', file);
  }
  fd.append('audit', 'true');
  fd.append('decode', 'true');
  fd.append('force_apollo', String(Boolean(opts.force_apollo)));
  fd.append('soft_declip', String(Boolean(opts.soft_declip)));

  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/tracks/upload`, {
    method: 'POST',
    body: fd,
  });
}

export function deleteTrack(projectName: string, trackId: string): Promise<{ deleted: boolean }> {
  return requestJson(
    `/api/projects/${encodeURIComponent(projectName)}/tracks/${encodeURIComponent(trackId)}`,
    { method: 'DELETE' },
  );
}

export interface VastCheckResult {
  available: boolean;
  host: string | null;
  port: number;
  user: string;
  key_path: string | null;
  key_exists: boolean;
  reason: string;
  local_device: string;
  local_device_label: string;
}

export function checkVastServer(payload: {
  ssh_command?: string;
  vast_host?: string;
  vast_port?: number;
  vast_user?: string;
  vast_key?: string;
  probe_ssh?: boolean;
}): Promise<VastCheckResult> {
  return requestJson('/api/vast/check', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function triggerUpscaleJob(
  projectName: string,
  payload: {
    mode: 'auto' | 'local' | 'local_cpu' | 'vast_ssh';
    local_device?: 'auto' | 'cuda' | 'mps' | 'cpu';
    fallback_to_local?: boolean;
    force_apollo: boolean;
    force?: boolean;
    track_ids?: string[];
    ssh_command?: string;
    vast_host?: string;
    vast_port?: number;
    vast_user?: string;
    vast_key?: string;
  },
): Promise<JobSummary> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/jobs/upscale`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function triggerEnhanceJob(
  projectName: string,
  payload: {
    mode: 'local' | 'local_cpu' | 'vast_ssh';
    preset: StemPreset;
    force_apollo: boolean;
    fallback_to_local?: boolean;
    ssh_command?: string;
    vast_host?: string;
    vast_port?: number;
    vast_user?: string;
    vast_key?: string;
    run_analysis: boolean;
    bpm_min?: number;
    bpm_max?: number;
    force_analysis?: boolean;
  },
): Promise<JobSummary> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/jobs/enhance`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function getMixPlan(projectName: string): Promise<MixPlan> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/plan`);
}

export async function getR3Report(projectName: string): Promise<R3FilterReport | null> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectName)}/r3-report`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return (await res.json()) as R3FilterReport;
}

export function generateMixPlan(
  projectName: string,
  payload: {
    mode: PlannerMode;
    exclude_outliers: boolean;
    mastering_profile: MasteringProfile;
  },
): Promise<MixPlan & { r3_report?: R3FilterReport | null }> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/plan/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function reorderMixPlan(
  projectName: string,
  payload: {
    track_order: string[];
    mode?: PlannerMode;
    mastering_profile?: MasteringProfile;
  },
): Promise<MixPlan> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/plan/reorder`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function patchTransition(
  projectName: string,
  index: number,
  patch: {
    base_transition?: BaseTransitionType | string;
    fx_overlays?: Array<string | { fx_type: string; params?: Record<string, unknown> }>;
    sampler_events?: SamplerEventSpec[];
    cue_out_bar?: number;
    cue_in_bar?: number;
    cue_out_shift_bars?: number;
    cue_in_shift_bars?: number;
    transition_bars?: number;
    target_bpm?: number;
    notes?: string;
    director_source?: 'auto_script' | 'agent_director' | 'user_manual';
    track_b_entry_mode?: TrackBEntryMode;
    crossfader_curve?: CrossfaderCurve;
    crossfader_speed?: CrossfaderSpeed;
    crossfader_beats?: number | null;
  },
): Promise<{ updated: boolean; index: number; transition: TransitionSpec }> {
  return requestJson(
    `/api/projects/${encodeURIComponent(projectName)}/plan/transitions/${index}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    },
  );
}

export function updateMixPlanSamplerEvents(
  projectName: string,
  samplerEvents: SamplerEventSpec[],
): Promise<{ updated: boolean; sampler_events: SamplerEventSpec[]; plan: MixPlan }> {
  return requestJson(
    `/api/projects/${encodeURIComponent(projectName)}/plan/sampler-events`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sampler_events: samplerEvents }),
    },
  );
}

export function listSamples(
  projectName: string,
): Promise<{ project_name: string; samples: SampleFileInfo[] }> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/samples`);
}

export function uploadSampleWav(
  projectName: string,
  file: File,
): Promise<SampleFileInfo> {
  const fd = new FormData();
  fd.append('file', file);
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/samples`, {
    method: 'POST',
    body: fd,
  });
}

export function deleteSample(
  projectName: string,
  filename: string,
): Promise<{ deleted: boolean; filename: string }> {
  return requestJson(
    `/api/projects/${encodeURIComponent(projectName)}/samples/${encodeURIComponent(filename)}`,
    { method: 'DELETE' },
  );
}

export function getSampleAudioUrl(projectName: string, filename: string): string {
  return `/api/projects/${encodeURIComponent(projectName)}/samples/${encodeURIComponent(filename)}/audio`;
}

export function listPreviews(projectName: string): Promise<{ project_name: string; previews: PreviewItem[] }> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/previews`);
}

export function renderPreviewJob(
  projectName: string,
  payload: { index?: number | null; all_transitions: boolean; run_qc: boolean },
): Promise<JobSummary> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/previews`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function runPreviewQc(projectName: string, index: number): Promise<TransitionQCResult> {
  return requestJson(
    `/api/projects/${encodeURIComponent(projectName)}/previews/${index}/qc`,
    { method: 'POST' },
  );
}

export function getExportStatus(projectName: string): Promise<ExportStatusPayload> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/export`);
}

export function getLiveDeck(projectName: string): Promise<LiveDeckPayload> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/live`);
}

export function uploadReferenceWav(
  projectName: string,
  file: File,
): Promise<{ filename: string; reference_path: string }> {
  const fd = new FormData();
  fd.append('file', file);
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/export/reference`, {
    method: 'POST',
    body: fd,
  });
}

export function triggerExportJob(
  projectName: string,
  payload: {
    profile: MasteringProfile;
    reference?: string | null;
    blend?: number | null;
    mp3: boolean;
    ab: boolean;
    force_render?: boolean;
  },
): Promise<JobSummary> {
  return requestJson(`/api/projects/${encodeURIComponent(projectName)}/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

function stageApiBase(projectName: string | null): string {
  return projectName
    ? `/api/projects/${encodeURIComponent(projectName)}/stage`
    : '/api/stage';
}

export function getStageConfig(projectName: string | null): Promise<StageConfigResponse> {
  return requestJson(`${stageApiBase(projectName)}/config`);
}

export function saveStageConfig(
  projectName: string | null,
  config: StageConfig,
): Promise<StageConfigResponse> {
  return requestJson(`${stageApiBase(projectName)}/config`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ config }),
  });
}

export function uploadStageLogo(
  projectName: string | null,
  file: File,
): Promise<{ project_name: string | null; logo_url: string | null; size_bytes: number }> {
  const fd = new FormData();
  fd.append('file', file);
  return requestJson(`${stageApiBase(projectName)}/logo`, {
    method: 'POST',
    body: fd,
  });
}

export async function deleteStageLogo(projectName: string | null): Promise<void> {
  const res = await fetch(`${stageApiBase(projectName)}/logo`, { method: 'DELETE' });
  if (!res.ok && res.status !== 204 && res.status !== 404) {
    throw new Error(`${res.status} ${res.statusText}`);
  }
}

export async function fetchStageEnvelope(projectName: string): Promise<StageAudioEnvelope | null> {
  const res = await fetch(
    `/api/projects/${encodeURIComponent(projectName)}/stage/envelope`,
    { cache: 'no-cache' },
  );
  if (!res.ok) return null;
  const buf = await res.arrayBuffer();
  return StageAudioEnvelope.fromArrayBuffer(buf);
}
