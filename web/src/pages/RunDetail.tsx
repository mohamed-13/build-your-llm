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
          <h1>{job.name}</h1>
          <div className="muted small">{spec.base_model} · {spec.method.toUpperCase()} · {spec.compute.backend === 'local' ? 'this machine' : `${spec.compute.backend === 'modal' ? 'Modal' : 'RunPod'} ${spec.compute.gpu}`} · {job.id}</div>
        </div>
        <div className="row">
          <span className={`pill big ${STATE_CLASS[state] ?? ''}`}>{state.replace('_', ' ')}</span>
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

      <div className="grid-main">
        <section className="card">
          <div className="card-head">
            <h2>Loss</h2>
            {last && (
              <span className="muted small">
                {state === 'succeeded'
                  ? `done · ${job.summary?.steps ?? last.total_steps} steps`
                  : `step ${last.step}/${last.total_steps} · epoch ${last.epoch.toFixed(2)} · ${progress}%`}
              </span>
            )}
          </div>
          {last && <div className="progress"><div style={{ width: `${progress}%` }} /></div>}
          <LossChart train={metrics.map((m) => [m.step, m.loss])} evalPts={evals.map((e) => [e.step, e.loss])} />
        </section>

        <section className="card">
          <h2>Numbers</h2>
          <div className="kv">
            <KV k="Train loss (last)" v={last?.loss?.toFixed(4)} />
            <KV k="Eval loss" v={job.summary?.eval_loss?.toFixed(4) ?? evals[evals.length - 1]?.loss?.toFixed(4)} />
            {task === 'image_cls' ? (
              <>
                <KV k="Eval accuracy" v={pct(job.summary?.eval_accuracy ?? lastEval?.accuracy)} />
                <KV k="Macro F1" v={job.summary?.eval_macro_f1?.toFixed(3)} />
                <KV k="Images / s" v={last?.images_per_s} />
              </>
            ) : (
              <>
                <KV k="Eval perplexity" v={job.summary?.eval_perplexity ?? lastEval?.perplexity} />
                <KV k="Tokens / s" v={last?.tokens_per_s} />
              </>
            )}
            <KV k="GPU memory (peak)" v={last?.gpu_mem_gb != null ? `${last.gpu_mem_gb} GB` : spec.compute.backend === 'local' ? 'CPU' : undefined} />
            <KV k="Planned memory" v={job.plan ? `~${job.plan.memory.total_gb} GB` : undefined} />
            <KV k="Trainable params" v={job.summary?.trainable_params?.toLocaleString()} />
            <KV k="Training time" v={job.summary ? `${job.summary.train_runtime_s}s (total ${job.summary.wall_s}s)` : undefined} />
          </div>
          {report && <div className="muted small">Data: {report.train_rows} train / {report.eval_rows} eval rows, {report.format} format.</div>}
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

      <section className="card">
        <h2>Log</h2>
        <div className="log" ref={logRef}>
          {events.map((e) => (
            <div key={e.seq} className={`log-line ${e.type} ${e.level ?? ''}`}>
              <span className="muted">{new Date(e.ts * 1000).toLocaleTimeString()}</span> {describe(e)}
            </div>
          ))}
        </div>
      </section>
    </>
  )
}

const pct = (x?: number | null) => (x == null ? undefined : `${(100 * x).toFixed(1)}%`)

function KV({ k, v }: { k: string; v?: string | number | null }) {
  return <div className="kv-row"><span className="muted">{k}</span><b>{v ?? '–'}</b></div>
}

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
