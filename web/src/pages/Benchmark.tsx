import { useEffect, useState } from 'react'

type Run = {
  error: string | null; peak_mem_gb: number; predicted_mem_gb: number; train_runtime_s: number; tokens_per_s: number
  eval_loss: number; exact_match: number | null; trainable_params: number; total_params: number; precision: string
  device: string; cost_usd: number; batch?: number; gradient_checkpointing?: boolean; label?: string
  predicted_mem_gb_recalibrated?: number
}
type Results = {
  config: { model: string; gpu: string; steps: number; batch: number; seq_len: number; gen_eval_rows: number; date: string }
  runs: Record<string, Run>
  best?: { note: string; runs: Record<string, Run> }
  estimator_note?: string
}

const LABEL: Record<string, string> = { full: 'Full fine-tune', lora: 'LoRA', qlora: 'QLoRA' }
const ORDER = ['full', 'lora', 'qlora']

export default function Benchmark() {
  const [r, setR] = useState<Results | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}benchmark.json`)
      .then((x) => (x.ok ? x.json() : Promise.reject(new Error('No benchmark results bundled with this build.'))))
      .then(setR)
      .catch((e) => setError(e.message))
  }, [])

  if (error) return <><h1>Benchmark</h1><div className="note">{error}</div></>
  if (!r) return <div className="muted">Loading…</div>
  const runs = ORDER.filter((m) => r.runs[m] && !r.runs[m].error).map((m) => [m, r.runs[m]] as const)
  const full = r.runs.full
  const c = r.config

  return (
    <>
      <h1>Benchmark: full vs LoRA vs QLoRA</h1>
      <p className="lead">
        Same model, data, steps and GPU; only the method changes. Measured with this app's own training code on a Modal{' '}
        {c.gpu} ({c.date}). <b>{c.model}</b>, text-to-SQL, {c.steps} steps × batch {c.batch}, rows up to {c.seq_len} tokens,
        gradient checkpointing on for all; accuracy is exact-match SQL on {c.gen_eval_rows} held-out questions.
      </p>

      <div className="bench-grid">
        <Bars title="Peak GPU memory" unit="GB" runs={runs} get={(x) => x.peak_mem_gb} base={full?.peak_mem_gb} lower />
        <Bars title="Training time" unit="s" runs={runs} get={(x) => x.train_runtime_s} base={full?.train_runtime_s} lower />
        <Bars title="Exact-match SQL accuracy" unit="%" runs={runs} get={(x) => (x.exact_match ?? 0) * 100} base={(full?.exact_match ?? 0) * 100} points />
        <Bars title="Trainable parameters" unit="M" runs={runs} get={(x) => x.trainable_params / 1e6} base={full?.trainable_params / 1e6} lower />
      </div>

      <section className="card">
        <h2>All numbers</h2>
        <Table runs={runs} full={full} />
        <p className="muted small">
          Memory is PyTorch's peak allocated GPU memory during training; time is the training loop only (no download or
          container start). Full fine-tuning keeps bf16 weights and optimizer state, the app's default, which is what lets
          a 1.5B model fit on a 24 GB GPU. Cost is the whole container lifetime at Modal's list price.
        </p>
      </section>

      {r.best && Object.keys(r.best.runs).length > 0 && (
        <section className="card">
          <h2>Each method at its fastest settings that fit {c.gpu === 'A10G' ? 'a 24 GB A10G' : `the ${c.gpu}`}</h2>
          <p className="muted small">{r.best.note}</p>
          <Table runs={ORDER.filter((m) => r.best!.runs[m] && !r.best!.runs[m].error).map((m) => [m, r.best!.runs[m]] as const)} full={r.best.runs.full ?? full} showSettings />
        </section>
      )}

      <section className="card">
        <h2>Does the pre-flight estimate hold up?</h2>
        <p className="muted small">
          Before any GPU is rented, the app predicts peak memory from the model architecture alone.{' '}
          {r.estimator_note ?? ''}
        </p>
        <table className="table compact">
          <thead><tr><th>Method</th><th>Settings</th><th>Predicted (at run time)</th><th>Recalibrated</th><th>Measured</th><th>Error now</th></tr></thead>
          <tbody>
            {[...runs.map(([m, x]) => [m, x, true] as const),
              ...ORDER.filter((m) => r.best?.runs[m]).map((m) => [m, r.best!.runs[m], false] as const)].map(([m, x, main]) => {
              const now = x.predicted_mem_gb_recalibrated ?? x.predicted_mem_gb
              return (
                <tr key={`${m}-${main}`}>
                  <td>{LABEL[m]}</td>
                  <td className="muted small">batch {x.batch ?? c.batch}, {(x.gradient_checkpointing ?? true) ? 'checkpointing' : 'no checkpointing'}</td>
                  <td>{x.predicted_mem_gb} GB</td><td>{now} GB</td><td>{x.peak_mem_gb} GB</td>
                  <td>{(((now - x.peak_mem_gb) / x.peak_mem_gb) * 100).toFixed(0)}%</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </section>

      <section className="card">
        <h2>Reproduce it</h2>
        <pre className="code">{`uv run --project trainer python bench/run_benchmark.py --gpu ${c.gpu}`}</pre>
        <p className="muted small">Runs on your own Modal account; the script prints its cost estimate first and stops at a budget you set (<code>--max-usd</code>).</p>
      </section>
    </>
  )
}

function Bars({ title, unit, runs, get, base, lower, points }: { title: string; unit: string; runs: (readonly [string, Run])[]; get: (r: Run) => number; base?: number; lower?: boolean; points?: boolean }) {
  const max = Math.max(...runs.map(([, x]) => get(x)), 1e-9)
  return (
    <section className="card">
      <h2>{title}</h2>
      <div className="bench-bars">
        {runs.map(([m, x]) => {
          const v = get(x)
          const d = base && m !== 'full' ? (points ? v - base : ((v - base) / base) * 100) : null
          return (
            <div key={m} className="bench-row">
              <span>{LABEL[m]}</span>
              <span className="bench-bar"><i className={m === 'full' ? 'full' : ''} style={{ width: `${(100 * v) / max}%` }} /></span>
              <span className="small">
                <b>{v >= 100 ? v.toFixed(0) : v.toFixed(v >= 10 ? 1 : 2)} {unit}</b>
                {d != null && <span className="muted"> ({d > 0 ? '+' : ''}{points ? `${d.toFixed(1)} pts` : `${d.toFixed(0)}%`})</span>}
              </span>
            </div>
          )
        })}
      </div>
      <div className="muted small">{lower ? 'Lower is better.' : 'Higher is better.'} {points ? 'Points' : 'Percentages'} are vs full fine-tuning.</div>
    </section>
  )
}

function Table({ runs, full, showSettings }: { runs: (readonly [string, Run])[]; full?: Run; showSettings?: boolean }) {
  const rel = (v: number, b?: number) => (b && v !== b ? ` (${v > b ? '+' : ''}${(((v - b) / b) * 100).toFixed(0)}%)` : '')
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Method</th>{showSettings && <th>Settings</th>}<th>Peak memory</th><th>Training time</th><th>Throughput</th>
          <th>Eval loss</th><th>Exact match</th><th>Trainable</th><th>Cost</th>
        </tr>
      </thead>
      <tbody>
        {runs.map(([m, x]) => (
          <tr key={m}>
            <td><b>{LABEL[m]}</b></td>
            {showSettings && <td className="muted small">batch {x.batch}{x.gradient_checkpointing === false ? ', no checkpointing' : ', checkpointing'}</td>}
            <td>{x.peak_mem_gb} GB{m !== 'full' ? rel(x.peak_mem_gb, full?.peak_mem_gb) : ''}</td>
            <td>{x.train_runtime_s.toFixed(0)} s{m !== 'full' ? rel(x.train_runtime_s, full?.train_runtime_s) : ''}</td>
            <td>{x.tokens_per_s.toLocaleString()} tok/s{m !== 'full' ? rel(x.tokens_per_s, full?.tokens_per_s) : ''}</td>
            <td>{x.eval_loss.toFixed(4)}</td>
            <td>{x.exact_match != null ? `${(100 * x.exact_match).toFixed(1)}%` : '–'}</td>
            <td>{((100 * x.trainable_params) / x.total_params).toFixed(2)}%</td>
            <td>${x.cost_usd.toFixed(3)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
