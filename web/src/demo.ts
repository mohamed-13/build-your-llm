// Demo mode (the GitHub Pages site): the real UI, answering every /api call from runs recorded
// on a real install (web/scripts/record_demo.py). Nothing trains and nothing leaves the browser.
// Enabled at build time with VITE_DEMO=1; the normal app never loads this file's data.

type Fixtures = {
  routes: Record<string, unknown>                         // "GET /api/jobs" -> JSON body
  events: Record<string, any[]>                           // job id -> recorded event stream
  chat: Record<string, Record<string, Record<string, { text: string; done: any }>>> // job -> row -> variant
  vision: Record<string, Record<string, Record<string, any>>>                         // job -> row -> variant
  plans: { key: string; loose: string; status: number; response: any }[]
  recorded: string
}

export const DEMO = import.meta.env.VITE_DEMO === '1'
const BASE = import.meta.env.BASE_URL
const READ_ONLY = 'This is the read-only demo: nothing can be trained or changed here. Install it from GitHub (one command) to fine-tune on your own data and compute.'

let fixtures: Fixtures
const realFetch = window.fetch.bind(window)

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
const refuse = (message = READ_ONLY) => json({ detail: { message } }, 403)
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

/** The fields that change a plan; everything else (lr, epochs, ...) does not affect memory or fit. */
export function planKey(d: any, loose = false): string {
  const parts = [d.task ?? 'text_sft', d.base_model, d.method, d.compute?.backend, d.compute?.backend === 'local' ? '' : d.compute?.gpu ?? '']
  if (!loose) parts.push(String(d.train?.batch_size), String(d.train?.grad_accum), String(!!d.train?.gradient_checkpointing), String(d.dataset?.max_seq_len))
  return parts.join('|')
}

function plan(draft: any) {
  const exact = fixtures.plans.find((p) => p.key === planKey(draft))
  if (exact) return json(exact.response, exact.status)
  const loose = fixtures.plans.find((p) => p.loose === planKey(draft, true) && p.status === 200)
  if (loose) {
    const r = structuredClone(loose.response)
    r.plan.message += ' (Demo: recorded for the default settings of this model, method and GPU.)'
    return json(r)
  }
  return json({ detail: { message: 'The demo has recorded estimates for the curated models with their default settings. Pick one of those, or install the app to check any Hugging Face model.' } }, 422)
}

function sseStream(chunks: { data: unknown; delay: number }[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder()
  return new ReadableStream({
    async start(ctrl) {
      for (const c of chunks) {
        await sleep(c.delay)
        ctrl.enqueue(enc.encode(`data: ${JSON.stringify(c.data)}\n\n`))
      }
      ctrl.close()
    },
  })
}

function chat(jobId: string, body: any) {
  const lastUser = [...(body.messages ?? [])].reverse().find((m: any) => m.role === 'user')?.content
  const samples = (fixtures.routes[`GET /api/jobs/${jobId}/samples`] as any[]) ?? []
  const sample = samples.find((s) => s.messages?.at(-1)?.content === lastUser)
  const rec = sample && fixtures.chat[jobId]?.[String(sample.row)]?.[body.variant]
  if (!rec) {
    const msg = 'The demo has recorded answers for the held-out examples only. Pick one of them, or install the app to try your own prompts.'
    return new Response(sseStream([{ data: { type: 'error', message: msg }, delay: 200 }]), { headers: { 'content-type': 'text/event-stream' } })
  }
  // Replay word by word, roughly at the recorded speed (capped so the demo feels quick).
  const words: string[] = rec.text.match(/\S+\s*|\s+/g) ?? []
  const delay = Math.max(8, Math.min(45, 1000 / Math.max(1, rec.done?.tokens_per_s ?? 30)))
  const chunks = words.map((w, i) => ({ data: { type: 'token', text: w }, delay: i === 0 ? 350 : delay }))
  chunks.push({ data: rec.done, delay: 30 })
  return new Response(sseStream(chunks), { headers: { 'content-type': 'text/event-stream' } })
}

function vision(jobId: string, body: any) {
  if (body.image_b64) return refuse('The demo can only replay recorded results for the example images. Install the app to try your own image.')
  const rec = fixtures.vision[jobId]?.[String(body.sample_row)]?.[body.variant ?? 'tuned']
  if (!rec) return refuse('No recorded result for this example.')
  if (!body.image_b64 && body.prompt) {
    const samples = (fixtures.routes[`GET /api/jobs/${jobId}/samples`] as any[]) ?? []
    const s = samples.find((x) => x.row === body.sample_row)
    const recordedPrompt = s?.messages?.filter((m: any) => m.role === 'user').at(-1)?.content
    if (recordedPrompt && body.prompt.trim() !== recordedPrompt.trim()) {
      return refuse('The demo has recorded answers for the dataset questions only. Install the app to ask your own.')
    }
  }
  return sleep(500).then(() => json(rec))
}

async function demoFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url, window.location.href)
  if (!url.pathname.includes('/api/')) return realFetch(input, init)
  const path = url.pathname.slice(url.pathname.indexOf('/api/'))
  const method = (init?.method ?? 'GET').toUpperCase()
  const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined
  await sleep(120) // a little latency so loading states are visible, as in the real app

  if (method === 'GET') {
    const hit = fixtures.routes[`GET ${path}`]
    return hit !== undefined ? json(hit) : json({ detail: 'Not in the demo recording' }, 404)
  }
  if (method === 'POST' && path === '/api/plan') return sleep(600).then(() => plan(body))
  let m = path.match(/^\/api\/jobs\/([^/]+)\/chat$/)
  if (method === 'POST' && m) return chat(m[1], body)
  m = path.match(/^\/api\/jobs\/([^/]+)\/vision$/)
  if (method === 'POST' && m) return vision(m[1], body)
  if (method === 'POST' && path.startsWith('/api/settings/test/')) {
    return json({ ok: false, detail: 'Demo: connections are tested in your own install.' })
  }
  return refuse()
}

/** Replays a job's recorded events: history first, then the rest at an accelerated pace. */
class DemoEventSource {
  onmessage: ((m: MessageEvent) => void) | null = null
  onerror: ((e: Event) => void) | null = null
  private listeners: Record<string, ((e: Event) => void)[]> = {}
  private closed = false
  readyState = 0
  constructor(url: string) {
    const id = url.match(/\/api\/jobs\/([^/]+)\/events/)?.[1] ?? ''
    const events = fixtures.events[id] ?? []
    this.play(events)
  }
  private async play(events: any[]) {
    this.readyState = 1
    // Space events by their real gaps, compressed so a whole run replays in about 6 seconds.
    const span = Math.max(1, (events.at(-1)?.ts ?? 0) - (events[0]?.ts ?? 0))
    const scale = 6000 / span
    let prev = events[0]?.ts ?? 0
    for (const ev of events) {
      if (this.closed) return
      await sleep(Math.min(600, Math.max(0, (ev.ts - prev) * scale)))
      prev = ev.ts
      this.onmessage?.(new MessageEvent('message', { data: JSON.stringify(ev) }))
    }
    if (!this.closed) for (const fn of this.listeners['end'] ?? []) fn(new Event('end'))
  }
  addEventListener(type: string, fn: (e: Event) => void) {
    ;(this.listeners[type] ??= []).push(fn)
  }
  removeEventListener() {}
  close() {
    this.closed = true
    this.readyState = 2
  }
}

export async function installDemo(): Promise<void> {
  fixtures = await realFetch(`${BASE}demo/fixtures.json`).then((r) => r.json())
  window.fetch = demoFetch as typeof window.fetch
  ;(window as any).EventSource = DemoEventSource
  // Downloads are links, not fetches: explain instead of a 404.
  document.addEventListener('click', (e) => {
    const a = (e.target as HTMLElement).closest?.('a')
    if (a && a.getAttribute('href')?.startsWith('/api/')) {
      e.preventDefault()
      alert('Downloads are disabled in the demo. In your own install this downloads the trained adapter or model as a .zip.')
    }
  }, true)
}

export const demoImageUrl = (datasetId: string, path: string) => `${BASE}demo/images/${datasetId}/${path}`
export const recordedAt = () => fixtures?.recorded
