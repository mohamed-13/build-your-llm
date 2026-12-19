import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type JobDetail, type JobEvent } from '../api'
import LossChart from '../components/LossChart'
import ExportCard from '../components/ExportCard'
import Playground from '../components/Playground'
import { ConfusionMatrix, VisionPlayground } from '../components/Vision'
import { STATE_CLASS } from './Runs'

const STEPS = ['queued', 'staging', 'provisioning', 'loading_model', 'training', 'evaluating', 'saving', 'succeeded']
const TERMINAL = new Set(['succeeded', 'failed', 'cancelled'])

export default function RunDetail({ id }: { id: string }) {
  const [job, setJob] = useState<JobDetail | null>(null)
  const [events, setEvents] = useState<JobEvent[]>([])
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    setEvents([])
    api.job(id).then(setJob)
    // Server-Sent Events: replays history, then streams live until the job ends.
    const es = new EventSource(`/api/jobs/${id}/events`)
    es.onmessage = (m) => {
      const ev: JobEvent = JSON.parse(m.data)
      setEvents((prev) => (prev.some((p) => p.seq === ev.seq) ? prev : [...prev, ev]))
      if (ev.type === 'status') api.job(id).then(setJob)
    }
    es.addEventListener('end', () => es.close())
    return () => es.close()
  }, [id])

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight })
  }, [events.length])

  const metrics = useMemo(() => events.filter((e) => e.type === 'metric'), [events])
  const evals = useMemo(() => events.filter((e) => e.type === 'eval' && !e.final), [events])
  const report = events.find((e) => e.type === 'report')?.data
  const last = metrics[metrics.length - 1]
  const statusEvents = events.filter((e) => e.type === 'status')
  const state = job?.state ?? statusEvents[statusEvents.length - 1]?.state ?? 'queued'
  const reached = new Set(statusEvents.map((e) => e.state))
  const failed = statusEvents.find((e) => e.state === 'failed')

  if (!job) return <div className="muted">Loading…</div>
  const spec = job.spec
  const task = spec.task ?? 'text_sft'
  const lastEval = evals[evals.length - 1]
  // Metrics are logged every few steps, so the last logged step can trail the real end.
  const progress = state === 'succeeded' ? 100 : last ? Math.round((100 * last.step) / Math.max(1, last.total_steps)) : 0

  return (
    <>
      <div className="title-row">
        <div>
          <h1>{job.name}<span className={`pill big ${STATE_CLASS[state] ?? ''}`}>{state.replace('_', ' ')}</span></h1>
          <div className="subtitle">
            {spec.base_model} · {spec.method}{spec.method !== 'full' ? ` r${spec.lora.r}` : ''} · {spec.compute.backend === 'local' ? 'this machine' : `${spec.compute.backend}/${spec.compute.gpu}`} · {job.id}
            {job.summary?.wall_s != null && ` · ${job.summary.wall_s}s`}
          </div>
        </div>
        <div className="row">
          {!TERMINAL.has(state) && (
            <button onClick={() => confirm('Cancel this run? Cloud GPUs are stopped too.') && api.cancel(id).then(() => api.job(id).then(setJob))}>
              Cancel
            </button>
          )}
          {state === 'succeeded' && (
            <a className="button primary" href={`/api/jobs/${id}/download?kind=${spec.method === 'full' ? 'model' : 'adapter'}`}>
              Download {spec.method === 'full' ? 'model' : 'adapter'} (.zip)
            </a>
          )}
        </div>
      </div>

      <div className="timeline">
        {STEPS.filter((s) => spec.compute.backend !== 'local' || !['staging', 'provisioning'].includes(s)).map((s) => (
          <div key={s} className={`tl-step ${reached.has(s) || s === 'queued' ? 'done' : ''} ${s === state ? 'now' : ''}`}>
            <i />{s.replace('_', ' ')}
          </div>
        ))}
      </div>

      {failed && (
        <section className="card error-card">
          <h2>Run failed</h2>
          <p>{failed.error}</p>
          {failed.raw && <details><summary>Technical details</summary><pre>{failed.raw}</pre></details>}
        </section>
      )}

      <div className="metrics">
        <Metric k="eval_loss" v={(job.summary?.eval_loss ?? lastEval?.loss)?.toFixed(4)} />
        {task === 'image_cls' ? (
          <>
            <Metric k="accuracy" v={pct(job.summary?.eval_accuracy ?? lastEval?.accuracy)} />
            <Metric k="macro_f1" v={job.summary?.eval_macro_f1?.toFixed(3)} />
            <Metric k="images/s" v={last?.images_per_s} />
          </>
        ) : (
          <>
            <Metric k="perplexity" v={(job.summary?.eval_perplexity ?? lastEval?.perplexity)?.toFixed?.(3)} />
            <Metric k="tokens/s" v={last?.tokens_per_s} />
          </>
        )}
        <Metric
          k="peak_mem"
          v={last?.gpu_mem_gb != null ? `${last.gpu_mem_gb} GB` : spec.compute.backend === 'local' ? 'CPU' : undefined}
          sub={job.plan ? `plan ~${job.plan.memory.total_gb} GB${last?.gpu_mem_gb != null ? ` · Δ ${delta(last.gpu_mem_gb, job.plan.memory.total_gb)}` : ''}` : undefined}
          tone={last?.gpu_mem_gb != null && job.plan && Math.abs(last.gpu_mem_gb - job.plan.memory.total_gb) / job.plan.memory.total_gb <= 0.25 ? 'ok' : undefined}
        />
        <Metric k="trainable" v={job.summary?.trainable_params != null ? millions(job.summary.trainable_params) : undefined}
          sub={job.summary?.trainable_params && job.summary?.total_params ? `${((100 * job.summary.trainable_params) / job.summary.total_params).toFixed(2)}% of ${millions(job.summary.total_params)}` : undefined} />
        <Metric k="train_time" v={job.summary ? `${job.summary.train_runtime_s}s` : undefined} sub={job.summary ? `total ${job.summary.wall_s}s` : undefined} />
      </div>

      <div className="split">
        <section className="card">
          <div className="card-head">
            <h2>Loss</h2>
          </div>
          {last && state !== 'succeeded' && <div className="progress"><div style={{ width: `${progress}%` }} /></div>}
          <LossChart train={metrics.map((m) => [m.step, m.loss])} evalPts={evals.map((e) => [e.step, e.loss])} />
          <div className="muted small mono">
            {last ? (state === 'succeeded' ? `done · ${job.summary?.steps ?? last.total_steps} steps` : `step ${last.step}/${last.total_steps} · epoch ${last.epoch.toFixed(2)} · ${progress}%`) : 'waiting for the first step…'}
            {report && ` · ${report.train_rows} train / ${report.eval_rows} eval rows (${report.format})`}
          </div>
        </section>

        <section className="card log-card">
          <h2>Events</h2>
          <div className="log" ref={logRef}>
            {events.map((e) => (
              <div key={e.seq} className={`log-line ev-${e.type} ${e.level ? `lv-${e.level}` : ''}`}>
                <span className="muted">{new Date(e.ts * 1000).toLocaleTimeString([], { hour12: false })}</span> {describe(e)}
              </div>
            ))}
          </div>
        </section>
      </div>

      {job.summary?.confusion_matrix && (
        <section className="card">
          <div className="card-head"><h2>Confusion matrix</h2><span className="muted small">held-out images · rows are the true class</span></div>
          <ConfusionMatrix cm={job.summary.confusion_matrix} perClass={job.summary.per_class} />
        </section>
      )}

      {state === 'succeeded' && task !== 'text_sft' && (
        <>
          <VisionPlayground jobId={id} datasetId={job.dataset_id} task={task} />
          <ExportCard jobId={id} method={spec.method} baseModel={spec.base_model} />
        </>
      )}

      {state === 'succeeded' && task === 'text_sft' && (
        <>
          <Playground jobId={id} systemPrompt={spec.dataset.system_prompt} modelLabel={`${spec.base_model} + ${spec.method === 'full' ? 'full fine-tune' : 'LoRA adapter'}`} />
          <ExportCard jobId={id} method={spec.method} baseModel={spec.base_model} />
        </>
      )}

    </>
  )
}

const pct = (x?: number | null) => (x == null ? undefined : `${(100 * x).toFixed(1)}%`)

function Metric({ k, v, sub, tone }: { k: string; v?: string | number | null; sub?: string; tone?: 'ok' | 'warn' }) {
  return (
    <div className="metric">
      <div className="metric-label">{k}</div>
      <div className="metric-value">{v ?? '–'}</div>
      {sub && <div className={`metric-sub ${tone ?? ''}`}>{sub}</div>}
    </div>
  )
}

const millions = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : `${(n / 1e6).toFixed(2)} M`)
const delta = (got: number, want: number) => `${got >= want ? '+' : ''}${Math.round((100 * (got - want)) / want)}%`

function describe(e: JobEvent): string {
  switch (e.type) {
    case 'status': return `● ${e.state.replace('_', ' ')}${e.model ? ` ${e.model}` : ''}${e.gpu ? ` (${e.gpu})` : ''}${e.error ? `: ${e.error}` : ''}`
    case 'metric': return `step ${e.step}/${e.total_steps}  loss ${e.loss.toFixed(4)}  lr ${e.lr?.toExponential(2)}  ${e.images_per_s != null ? `${e.images_per_s} img/s` : `${e.tokens_per_s} tok/s`}`
    case 'eval': return `eval${e.final ? ' (final)' : ''} @ step ${e.step}: loss ${e.loss?.toFixed(4)}, ${e.accuracy != null ? `accuracy ${(100 * e.accuracy).toFixed(1)}%` : `perplexity ${e.perplexity}`}`
    case 'report': return `data: ${e.data.usable_rows} rows (${e.data.format}), ${e.data.warnings.length} warnings`
    case 'artifact': return `saved ${e.kind}`
    case 'remote': return e.backend === 'runpod' ? `RunPod pod ${e.pod_id} created (~$${e.cost_per_hr ?? '?'}/hr)` : `remote job started on ${e.backend}`
    default: return e.msg ?? JSON.stringify(e)
  }
}
