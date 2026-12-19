import Journey from '../components/Journey'
import { useEffect, useMemo, useState } from 'react'
import { api, ApiError, TASKS, usd, type Catalog, type Dataset, type Draft, type PlanResponse, type Suggestion, type Task } from '../api'
import { go } from '../App'
import { DataReportView } from '../components/DataReport'

const METHODS = [
  { id: 'lora', label: 'LoRA', desc: 'Trains small adapter matrices (~1–2% of weights). The best default.' },
  { id: 'qlora', label: 'QLoRA', desc: 'LoRA on a 4-bit base model: ~4× less weight memory. Needs an NVIDIA GPU.' },
  { id: 'full', label: 'Full', desc: 'Updates every weight. Most memory; rarely needed.' },
] as const

// Sensible starting points per task; the preset buttons and advanced settings refine them.
const TASK_DEFAULTS: Record<Task, Record<string, any>> = {
  text_sft: { base_model: 'HuggingFaceTB/SmolLM2-135M-Instruct', method: 'lora', dataset: { max_seq_len: 512 },
    train: { epochs: 3, lr: 2e-4, batch_size: 4, grad_accum: 4, gradient_checkpointing: true } },
  image_cls: { base_model: 'facebook/dinov2-small', method: 'lora', dataset: { max_seq_len: 512 },
    train: { epochs: 5, lr: 5e-4, batch_size: 16, grad_accum: 1, gradient_checkpointing: false } },
  vlm_sft: { base_model: 'HuggingFaceTB/SmolVLM-256M-Instruct', method: 'lora', dataset: { max_seq_len: 1024, image_size: 512 },
    train: { epochs: 3, lr: 1e-4, batch_size: 2, grad_accum: 4, gradient_checkpointing: true } },
}

const DEFAULT: Omit<Draft, 'dataset_id'> = {
  base_model: 'HuggingFaceTB/SmolLM2-135M-Instruct',
  task: 'text_sft',
  method: 'lora',
  dataset: { max_seq_len: 512, eval_split: 0.1 },
  lora: { r: 16, alpha: 32 },
  train: { epochs: 3, lr: 2e-4, batch_size: 4, grad_accum: 4, gradient_checkpointing: true },
  eval: { every_steps: 50 },
  compute: { backend: 'local', gpu: null },
}

function merge<T>(base: T, patch: Record<string, any>): T {
  const out: any = { ...base }
  for (const [k, v] of Object.entries(patch)) out[k] = v && typeof v === 'object' && !Array.isArray(v) ? { ...out[k], ...v } : v
  return out
}

export default function NewRun({ initialDataset }: { initialDataset?: string }) {
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [draft, setDraft] = useState<Draft>({ ...DEFAULT, dataset_id: initialDataset ?? '' })
  const [preset, setPreset] = useState('balanced')
  const [plan, setPlan] = useState<PlanResponse | null>(null)
  const [planning, setPlanning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [approved, setApproved] = useState(false)
  const [launching, setLaunching] = useState(false)

  useEffect(() => {
    api.catalog().then(setCatalog)
    api.datasets().then((ds) => {
      const ok = ds.filter((d) => d.ok)
      setDatasets(ok)
      const initial = ok.find((d) => d.id === initialDataset)
      if (initial && (initial.task ?? 'text_sft') !== 'text_sft') {
        setDraft((d) => merge({ ...d, task: initial.task! }, TASK_DEFAULTS[initial.task!]))
      } else {
        setDraft((d) => (d.dataset_id || !ok.length ? d : { ...d, dataset_id: ok.find((x) => (x.task ?? 'text_sft') === 'text_sft')?.id ?? '' }))
      }
    })
  }, [])

  // Any change invalidates the plan and the approval: you approve exactly what will run.
  const update = (patch: Record<string, any>) => {
    setDraft((d) => merge(d, patch))
    setPlan(null)
    setApproved(false)
    setError(null)
  }

  const chooseTask = (task: Task) => {
    const first = datasets.find((d) => (d.task ?? 'text_sft') === task)
    update({ ...TASK_DEFAULTS[task], task, dataset_id: first?.id ?? '' })
  }

  const applyPreset = (key: string) => {
    setPreset(key)
    const p = catalog?.presets[key]
    if (p) update({ lora: p.lora, train: draft.task === 'text_sft' ? p.train : { epochs: p.train.epochs } })
  }

  const check = async (d: Draft = draft) => {
    setPlanning(true)
    setError(null)
    setApproved(false)
    try {
      setPlan(await api.plan(d))
    } catch (e: any) {
      setPlan(null)
      setError(e instanceof ApiError ? e.message : String(e))
    } finally {
      setPlanning(false)
    }
  }

  const applySuggestion = (s: Suggestion) => {
    const next = merge(draft, s.changes)
    setDraft(next)
    check(next)
  }

  const launch = async (force = false) => {
    if (!plan) return
    setLaunching(true)
    try {
      const { id } = await api.launch(draft, plan.approval_token, force)
      go(`runs/${id}`)
    } catch (e: any) {
      if (e instanceof ApiError && e.status === 409) {
        setPlan(e.body) // the plan changed (e.g. dataset edited): show the new one and ask again
        setApproved(false)
        setError('The plan changed since you checked it. Review it and approve again.')
      } else setError(e.message)
    } finally {
      setLaunching(false)
    }
  }

  const model = useMemo(() => catalog?.models.find((m) => m.id === draft.base_model), [catalog, draft.base_model])
  const taskDatasets = datasets.filter((d) => (d.task ?? 'text_sft') === draft.task)
  const isText = draft.task === 'text_sft'
  const chosenOption = plan?.plan.options.find((o) => o.gpu === draft.compute.gpu)
  if (!catalog) return <div className="muted">Loading…</div>

  return (
    <>
      <Journey current="model" />
      <h1>Train a model</h1>
      <p className="lead">Pick data, a base model and where to train. You'll see memory, time and cost before anything runs.</p>

      <section className="card">
        <h2>1 · Task & data</h2>
        <div className="choices">
          {TASKS.map((t) => (
            <label key={t.id} className={`choice ${draft.task === t.id ? 'selected' : ''}`}>
              <input type="radio" name="task" checked={draft.task === t.id} onChange={() => chooseTask(t.id)} />
              <div><b>{t.label}</b><div className="muted small">{t.desc}</div></div>
            </label>
          ))}
        </div>
        {taskDatasets.length === 0 ? (
          <p className="muted">No valid datasets for this task yet. <a href="#/datasets">Upload one first →</a></p>
        ) : (
          <div className="grid2">
            <label className="field">
              <span>Dataset</span>
              <select value={draft.dataset_id} onChange={(e) => update({ dataset_id: e.target.value })}>
                {taskDatasets.map((d) => <option key={d.id} value={d.id}>{d.name} · {d.format} · {d.usable_rows} rows</option>)}
              </select>
            </label>
            {draft.task !== 'image_cls' && <label className="field">
              <span>System prompt (optional, for rows without one)</span>
              <input value={draft.dataset.system_prompt ?? ''} placeholder="You are a helpful assistant…"
                onChange={(e) => update({ dataset: { system_prompt: e.target.value || null } })} />
            </label>}
          </div>
        )}
      </section>

      <section className="card">
        <h2>2 · Base model</h2>
        <div className="models">
          {catalog.models.filter((m) => m.task === draft.task).map((m) => (
            <button key={m.id} className={`model ${draft.base_model === m.id ? 'selected' : ''}`} onClick={() => update({ base_model: m.id })}>
              <div className="model-name">{m.label}</div>
              <div className="muted small">{m.params_b}B params · {m.license}{m.gated ? ' · gated' : ''}</div>
              {m.note && <div className="small">{m.note}</div>}
            </button>
          ))}
        </div>
        <label className="field">
          <span>…or any Hugging Face model ID</span>
          <input value={draft.base_model} onChange={(e) => update({ base_model: e.target.value.trim() })} />
        </label>
        {!model && <div className="note warn">! Not in the curated list: it must be {{ text_sft: 'a causal language model', image_cls: 'an image-classification model (ViT-style)', vlm_sft: 'an image-text-to-text model' }[draft.task]} with safetensors weights.</div>}
      </section>

      <section className="card">
        <h2>3 · Method</h2>
        <div className="choices">
          {METHODS.filter((m) => !(draft.task === 'image_cls' && m.id === 'qlora')).map((m) => (
            <label key={m.id} className={`choice ${draft.method === m.id ? 'selected' : ''}`}>
              <input type="radio" name="method" checked={draft.method === m.id} onChange={() => update({ method: m.id })} />
              <div><b>{m.label}</b><div className="muted small">{m.desc}</div></div>
            </label>
          ))}
        </div>
        <div className="row presets">
          <span className="muted small">Preset</span>
          {Object.entries(catalog.presets).map(([k, p]) => (
            <button key={k} className={preset === k ? 'chip selected' : 'chip'} onClick={() => applyPreset(k)}>{p.label}</button>
          ))}
        </div>
        <details className="advanced">
          <summary>Advanced settings</summary>
          <div className="grid4">
            <Num label="LoRA rank (r)" v={draft.lora.r} on={(v) => update({ lora: { r: v } })} />
            <Num label="LoRA alpha" v={draft.lora.alpha} on={(v) => update({ lora: { alpha: v } })} />
            <Num label="Epochs" v={draft.train.epochs} step={0.5} on={(v) => update({ train: { epochs: v } })} />
            <Num label="Learning rate" v={draft.train.lr} step={0.00005} on={(v) => update({ train: { lr: v } })} />
            <Num label="Batch size" v={draft.train.batch_size} on={(v) => update({ train: { batch_size: v } })} />
            <Num label="Grad accumulation" v={draft.train.grad_accum} on={(v) => update({ train: { grad_accum: v } })} />
            {draft.task !== 'image_cls' && <Num label={isText ? 'Max sequence length' : 'Max tokens (incl. image)'} v={draft.dataset.max_seq_len} step={64} on={(v) => update({ dataset: { max_seq_len: v } })} />}
            {draft.task === 'vlm_sft' && <Num label="Image size (longest edge, px)" v={draft.dataset.image_size} step={64} on={(v) => update({ dataset: { image_size: v } })} />}
            <Num label="Eval split" v={draft.dataset.eval_split} step={0.05} on={(v) => update({ dataset: { eval_split: v } })} />
            <Num label="Eval every N steps" v={draft.eval.every_steps} on={(v) => update({ eval: { every_steps: v } })} />
            <label className="field check">
              <input type="checkbox" checked={!!draft.train.gradient_checkpointing}
                onChange={(e) => update({ train: { gradient_checkpointing: e.target.checked } })} />
              <span>Gradient checkpointing (less memory, ~25% slower)</span>
            </label>
          </div>
        </details>
      </section>

      <section className="card">
        <h2>4 · Compute</h2>
        <div className="choices">
          <label className={`choice ${draft.compute.backend === 'local' ? 'selected' : ''}`}>
            <input type="radio" checked={draft.compute.backend === 'local'} onChange={() => update({ compute: { backend: 'local', gpu: null } })} />
            <div><b>This machine</b><div className="muted small">Free. CPU is fine for tiny models (SmolLM2); uses an NVIDIA GPU if present.</div></div>
          </label>
          <label className={`choice ${draft.compute.backend === 'modal' ? 'selected' : ''}`}>
            <input type="radio" checked={draft.compute.backend === 'modal'} onChange={() => update({ compute: { backend: 'modal', gpu: draft.compute.gpu ?? 'T4' } })} />
            <div><b>Modal (your account)</b><div className="muted small">Cloud GPU billed per second to your Modal workspace.</div></div>
          </label>
          {catalog.features.runpod && <label className={`choice ${draft.compute.backend === 'runpod' ? 'selected' : ''}`}>
            <input type="radio" checked={draft.compute.backend === 'runpod'}
              onChange={() => update({ compute: { backend: 'runpod', gpu: catalog.runpod_gpus[0]?.id ?? 'NVIDIA RTX A5000', cloud: 'SECURE' } })} />
            <div><b>RunPod (your account)</b><div className="muted small">A GPU pod created for this run and terminated right after. First run installs PyTorch (~4–10 min).</div></div>
          </label>}
        </div>
        {draft.compute.backend === 'modal' && (
          <label className="field narrow">
            <span>GPU</span>
            <select value={draft.compute.gpu ?? 'T4'} onChange={(e) => update({ compute: { gpu: e.target.value } })}>
              {catalog.gpus.map((g) => <option key={g.id} value={g.id}>{g.id} · {g.vram_gb} GB · ~${g.usd_per_hr.toFixed(2)}/hr</option>)}
            </select>
          </label>
        )}
        {draft.compute.backend === 'runpod' && (
          <div className="grid2">
            <label className="field">
              <span>GPU {catalog.runpod_gpus.some((g) => g.live) ? '(live prices)' : '(approximate prices)'}</span>
              <select value={draft.compute.gpu ?? ''} onChange={(e) => update({ compute: { gpu: e.target.value } })}>
                {catalog.runpod_gpus.map((g) => <option key={g.id} value={g.id}>{g.id.replace('NVIDIA ', '')} · {g.vram_gb} GB · ~${g.usd_per_hr.toFixed(2)}/hr</option>)}
              </select>
            </label>
            <label className="field">
              <span>Cloud tier</span>
              <select value={draft.compute.cloud ?? 'SECURE'} onChange={(e) => update({ compute: { cloud: e.target.value } })}>
                <option value="SECURE">Secure Cloud (data centres, recommended for private data)</option>
                <option value="COMMUNITY">Community Cloud (cheaper, hosted by individuals)</option>
              </select>
            </label>
          </div>
        )}
        <div className="row">
          <button className="primary" disabled={!draft.dataset_id || planning} onClick={() => check()}>
            {planning ? 'Checking… (first time downloads the model config)' : plan ? 'Re-check' : 'Check memory, time & cost'}
          </button>
        </div>
        {error && <div className="note bad">{error}</div>}
      </section>

      {plan && (
        <section className={`card plan verdict-${plan.plan.verdict}`}>
          <div className="card-head">
            <h2>5 · Pre-flight check</h2>
            <span className={`pill ${{ fits: 'ok', cpu: 'ok', tight: 'warn', no: 'bad' }[plan.plan.verdict]}`}>
              {{ fits: 'Fits', cpu: 'CPU run', tight: 'Tight', no: "Won't fit" }[plan.plan.verdict]}
            </span>
          </div>
          <div className="verdict">{plan.plan.message}</div>

          <MemoryBar m={plan.plan.memory} vram={chosenOption?.vram_gb} />

          {plan.plan.suggestions.length > 0 && (
            <div className="suggestions">
              <h3>Suggestions</h3>
              {plan.plan.suggestions.map((s, i) => (
                <div key={i} className={`suggestion ${s.kind}`}>
                  <div>
                    <b>{s.title}</b>
                    <div className="muted small">{s.detail}</div>
                  </div>
                  {s.kind !== 'model' && <button onClick={() => applySuggestion(s)}>Apply & re-check</button>}
                </div>
              ))}
            </div>
          )}

          {draft.compute.backend !== 'local' && (
            <details className="advanced" open={plan.plan.verdict !== 'fits'}>
              <summary>All GPUs for this job</summary>
              <table className="table">
                <thead><tr><th>GPU</th><th>Memory</th><th>Fit</th><th>Time (rough)</th><th>Cost (rough)</th><th /></tr></thead>
                <tbody>
                  {plan.plan.options.map((o) => (
                    <tr key={o.gpu} className={o.gpu === draft.compute.gpu ? 'current' : ''}>
                      <td><b>{o.gpu}</b></td>
                      <td>{o.vram_gb} GB</td>
                      <td><span className={`pill ${{ fits: 'ok', tight: 'warn', no: 'bad' }[o.fit]}`}>{o.fit === 'no' ? 'no' : `${o.usage_pct}%`}</span></td>
                      <td>{o.minutes[0]}–{o.minutes[1]} min</td>
                      <td>{usd(o.usd[0], o.usd[1])}</td>
                      <td>{o.gpu !== draft.compute.gpu && o.fit !== 'no' && (
                        <button className="ghost small" onClick={() => applySuggestion({ kind: 'gpu', title: '', detail: '', changes: { compute: { gpu: o.gpu } }, memory_gb: null, gpu: o.gpu })}>Use</button>
                      )}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}

          <details className="advanced">
            <summary>Data check for this model ({draft.task === 'image_cls' ? `${plan.data_report.token_stats?.images ?? '?'} images` : `${plan.data_report.token_stats?.total_tokens?.toLocaleString() ?? '?'} tokens`})</summary>
            <DataReportView report={plan.data_report} />
          </details>

          <div className="launch">
            {plan.plan.needs_approval && plan.plan.verdict !== 'no' && (
              <label className="approve">
                <input type="checkbox" checked={approved} onChange={(e) => setApproved(e.target.checked)} />
                <span>
                  {chosenOption
                    ? <>I approve running this on a <b>{chosenOption.gpu}</b> in my {draft.compute.backend === 'runpod' ? 'RunPod' : 'Modal'} account (estimated <b>{usd(chosenOption.usd[0], chosenOption.usd[1])}</b>, {chosenOption.minutes[0]}–{chosenOption.minutes[1]} min){draft.compute.backend === 'runpod' ? '. The pod is terminated when the run ends' : ''}.</>
                    : <>I understand this may run out of memory.</>}
                  {plan.plan.verdict === 'tight' && ' It may run out of memory on long batches.'}
                </span>
              </label>
            )}
            <div className="row">
              {plan.plan.verdict === 'no' ? (
                <>
                  <button disabled>Won't fit: apply a suggestion above</button>
                  <button className="ghost small" onClick={() => confirm('The estimate says this will run out of memory. Launch anyway? You may pay for a failed run.') && launch(true)}>
                    Launch anyway
                  </button>
                </>
              ) : (
                <button className="primary big" disabled={launching || (plan.plan.needs_approval && !approved)} onClick={() => launch()}>
                  {launching ? 'Launching…' : 'Start training'}
                </button>
              )}
            </div>
            <div className="muted small">Estimates: memory ±25%, time and cost rough; prices approximate. {String(plan.plan.assumptions.seq_len_used)}-token {draft.task === 'image_cls' ? 'images' : 'batches'} assumed.</div>
          </div>
        </section>
      )}
    </>
  )
}

function Num({ label, v, on, step = 1 }: { label: string; v?: number; on: (v: number) => void; step?: number }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input type="number" step={step} value={v ?? ''} onChange={(e) => on(Number(e.target.value))} />
    </label>
  )
}

function MemoryBar({ m, vram }: { m: PlanResponse['plan']['memory']; vram?: number }) {
  const parts = [
    ['Weights', m.weights_gb, 'w'],
    ['Trainable + optimizer', m.trainable_gb, 't'],
    ['Activations', m.activations_gb, 'a'],
    ['Logits', m.logits_gb, 'l'],
    ['Overhead', m.overhead_gb, 'o'],
  ] as const
  const scale = Math.max(vram ?? 0, m.total_gb)
  return (
    <div className="membar">
      <div className="membar-track">
        {parts.map(([label, gb, cls]) => (
          <div key={label} className={`seg ${cls}`} style={{ width: `${(100 * gb) / scale}%` }} title={`${label}: ${gb} GB`} />
        ))}
        {vram && <div className="vram-line" style={{ left: `${(100 * vram) / scale}%` }} title={`GPU memory: ${vram} GB`} />}
      </div>
      <div className="legend">
        {parts.map(([label, gb, cls]) => <span key={label}><i className={`dot ${cls}`} />{label} {gb} GB</span>)}
        <span><b>Total ~{m.total_gb} GB</b>{vram ? ` of ${vram} GB` : ''}</span>
      </div>
    </div>
  )
}
