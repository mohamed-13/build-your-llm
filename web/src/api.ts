// Thin typed client for the FastAPI back end (server/byollm_server/main.py).
import { DEMO, demoImageUrl } from './demo'

export type Message = { role: 'system' | 'user' | 'assistant'; content: string }

export type DataReport = {
  ok: boolean
  format: string | null
  total_rows: number
  usable_rows: number
  train_rows: number
  eval_rows: number
  dropped_count: number
  dropped: { row: number; reason: string }[]
  duplicates: number
  unknown_columns: string[]
  errors: string[]
  warnings: string[]
  info: string[]
  token_stats: { count?: number; min?: number; median?: number; p95?: number; max?: number; total_tokens?: number; images?: number } | null
  task?: Task
  vision?: { classes?: Record<string, number>; image_size?: { min: number[]; median: number[]; max: number[] }; unused_images?: number } | null
}

export type Task = 'text_sft' | 'image_cls' | 'vlm_sft'
export const TASKS: { id: Task; label: string; desc: string }[] = [
  { id: 'text_sft', label: 'Text', desc: 'Chat / instruction data → a language model that answers your way.' },
  { id: 'image_cls', label: 'Image classification', desc: 'Folders of images per class → a classifier for your labels.' },
  { id: 'vlm_sft', label: 'Vision-language', desc: 'Image + question → answer pairs → a model that talks about images.' },
]
export type ImagePreviewRow = { row: number; image: string; label: string | null; messages: Message[] | null; split: string | null }
export type TextPreviewRow = { row: number; messages: Message[] | null; text: string | null }
export type Dataset = { id: string; name: string; size_bytes: number; created: number; ok?: boolean; format?: string; usable_rows?: number; task?: Task }
export type DatasetDetail = Dataset & { report: DataReport; preview: (TextPreviewRow | ImagePreviewRow)[] }

export type ModelInfo = { id: string; label: string; params_b: number; gated: boolean; license: string; note: string; task: Task }
export type Gpu = { id: string; vram_gb: number; usd_per_hr: number; tflops: number; bf16: boolean }
export type Preset = { label: string; lora: Record<string, number>; train: Record<string, number> }
export type Catalog = { models: ModelInfo[]; presets: Record<string, Preset>; gpus: Gpu[]; runpod_gpus: (Gpu & { live?: boolean })[]; features: { runpod: boolean } }

export type GpuOption = { gpu: string; vram_gb: number; fit: 'fits' | 'tight' | 'no'; usage_pct: number; usd_per_hr: number; minutes: [number, number]; usd: [number, number] }
export type Suggestion = { kind: 'settings' | 'gpu' | 'model'; title: string; detail: string; changes: Record<string, any>; memory_gb: number | null; gpu: string | null }
export type Plan = {
  model: { id: string; params_b: number; lora_params: number | null }
  method: string
  gpu: string | null
  memory: { weights_gb: number; trainable_gb: number; activations_gb: number; logits_gb: number; overhead_gb: number; total_gb: number }
  verdict: 'fits' | 'tight' | 'no' | 'cpu'
  message: string
  options: GpuOption[]
  suggestions: Suggestion[]
  needs_approval: boolean
  assumptions: Record<string, any>
}
export type PlanResponse = { plan: Plan; approval_token: string; data_report: DataReport; reason?: string }

export type Draft = {
  name?: string
  dataset_id: string
  base_model: string
  task: Task
  method: 'full' | 'lora' | 'qlora'
  dataset: { max_seq_len?: number; eval_split?: number; system_prompt?: string | null; image_size?: number }
  lora: { r?: number; alpha?: number }
  train: { epochs?: number; lr?: number; batch_size?: number; grad_accum?: number; gradient_checkpointing?: boolean; max_steps?: number }
  eval: { every_steps?: number }
  compute: { backend: 'local' | 'modal' | 'runpod'; gpu?: string | null; cloud?: 'SECURE' | 'COMMUNITY' }
}

export type Job = {
  id: string; name: string; state: string; error: string | null; created: number; updated: number
  base_model: string; method: string; backend: string; gpu: string | null; summary: Record<string, any> | null; task?: Task
}
export type JobDetail = Omit<Job, 'base_model' | 'method' | 'backend' | 'gpu'> & { spec: any; plan: Plan | null; remote: any; dataset_id: string }

export type JobEvent = { seq: number; type: string; ts: number; [k: string]: any }

export class ApiError extends Error {
  status: number
  body: any
  constructor(status: number, body: any) {
    super(typeof body?.detail === 'string' ? body.detail : body?.detail?.message ?? `Request failed (${status})`)
    this.status = status
    this.body = body
  }
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} }
  if (body instanceof FormData) init.body = body
  else if (body !== undefined) {
    init.body = JSON.stringify(body)
    ;(init.headers as Record<string, string>)['Content-Type'] = 'application/json'
  }
  const r = await fetch(path, init)
  const data = r.headers.get('content-type')?.includes('json') ? await r.json() : await r.text()
  if (!r.ok) throw new ApiError(r.status, data)
  return data as T
}

export const api = {
  health: () => call<{ ok: boolean; local_gpu_gb: number | null; features: { runpod: boolean } }>('GET', '/api/health'),
  catalog: () => call<Catalog>('GET', '/api/catalog'),
  settings: () => call<{ secrets: Record<string, { label: string; set: boolean; hint: string | null }>; modal_machine_login: boolean }>('GET', '/api/settings'),
  saveSecrets: (values: Record<string, string | null>) => call('PUT', '/api/settings/secrets', { values }),
  test: (provider: 'modal' | 'huggingface' | 'runpod') => call<{ ok: boolean; detail: string }>('POST', `/api/settings/test/${provider}`),
  datasets: () => call<Dataset[]>('GET', '/api/datasets'),
  dataset: (id: string) => call<DatasetDetail>('GET', `/api/datasets/${id}`),
  upload: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return call<DatasetDetail>('POST', '/api/datasets', fd)
  },
  deleteDataset: (id: string) => call('DELETE', `/api/datasets/${id}`),
  plan: (draft: Draft) => call<PlanResponse>('POST', '/api/plan', draft),
  launch: (draft: Draft, approval_token?: string, force = false) => call<{ id: string }>('POST', '/api/jobs', { draft, approval_token, force }),
  jobs: () => call<Job[]>('GET', '/api/jobs'),
  job: (id: string) => call<JobDetail>('GET', `/api/jobs/${id}`),
  cancel: (id: string) => call('POST', `/api/jobs/${id}/cancel`),
  samples: (id: string) => call<unknown[]>('GET', `/api/jobs/${id}/samples`),
  vision: (id: string, body: { sample_row?: number; image_b64?: string; prompt?: string; variant: 'base' | 'tuned' }) =>
    call<VisionResult>('POST', `/api/jobs/${id}/vision`, body),
}

export const imageUrl = (datasetId: string, path: string) =>
  DEMO ? demoImageUrl(datasetId, path) : `/api/datasets/${datasetId}/image?path=${encodeURIComponent(path)}`
export type VisionSample = { row: number; held_out: boolean; image: string; label: string | null; messages: Message[] | null; reference: string }
export type VisionResult = { predictions?: { label: string; score: number }[]; text?: string; tokens?: number; ms?: number; variant: string }

export const fmtBytes = (n: number) => (n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`)
export const fmtTime = (ts: number) => new Date(ts * 1000).toLocaleString()
export const usd = (a: number, b: number) => (b < 0.01 ? '< $0.01' : a === b ? `$${a.toFixed(2)}` : `$${a.toFixed(2)}–$${b.toFixed(2)}`)

// ---------------------------------------------------------------- playground

export type Sample = { row: number; held_out: boolean; messages: Message[]; reference: string }
export type ChatEvent =
  | { type: 'token'; text: string }
  | { type: 'done'; variant: string; tokens: number; seconds: number; tokens_per_s: number | null }
  | { type: 'error'; message: string }

export const samples = (jobId: string) => call<Sample[]>('GET', `/api/jobs/${jobId}/samples`)

/** POSTs a chat request and calls onEvent for each Server-Sent Event as it streams in. */
export async function streamChat(
  jobId: string,
  body: { messages: Message[]; variant: 'base' | 'tuned'; max_new_tokens: number; temperature: number },
  onEvent: (e: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(`/api/jobs/${jobId}/chat`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
  })
  if (!r.ok || !r.body) {
    const data = await r.json().catch(() => ({}))
    throw new ApiError(r.status, data)
  }
  const reader = r.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    let i
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const line = buf.slice(0, i).trim()
      buf = buf.slice(i + 2)
      if (line.startsWith('data: ')) onEvent(JSON.parse(line.slice(6)))
    }
  }
}
