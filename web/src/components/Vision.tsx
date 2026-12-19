// Vision UI pieces: dataset thumbnails, the confusion matrix, and the image playground.
import { useEffect, useRef, useState } from 'react'
import { ApiError, api, imageUrl, type ImagePreviewRow, type VisionResult, type VisionSample } from '../api'

export function ImagePreview({ datasetId, rows }: { datasetId: string; rows: ImagePreviewRow[] }) {
  return (
    <div className="preview">
      <div className="muted small">First {rows.length} examples, as the model will see them.</div>
      <div className="thumbs">
        {rows.map((r) => (
          <figure key={r.row} className="thumb">
            <img src={imageUrl(datasetId, r.image)} alt={r.label ?? `row ${r.row}`} loading="lazy" />
            <figcaption>
              {r.label != null ? <span className="pill">{r.label}</span> : (
                <>
                  <div className="small muted">{r.messages?.filter((m) => m.role === 'user').at(0)?.content}</div>
                  <div className="small"><b>{r.messages?.at(-1)?.content}</b></div>
                </>
              )}
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  )
}

export function ClassCounts({ classes }: { classes: Record<string, number> }) {
  const max = Math.max(...Object.values(classes), 1)
  return (
    <div className="classes">
      {Object.entries(classes).map(([c, n]) => (
        <div key={c} className="class-row">
          <span className="class-name">{c}</span>
          <span className="class-bar"><i style={{ width: `${(100 * n) / max}%` }} /></span>
          <span className="muted small">{n}</span>
        </div>
      ))}
    </div>
  )
}

export function ConfusionMatrix({ cm, perClass }: { cm: { labels: string[]; matrix: number[][] }; perClass?: Record<string, { precision: number; recall: number; f1: number; support: number }> }) {
  const max = Math.max(...cm.matrix.flat(), 1)
  return (
    <div className="cm-wrap">
      <table className="cm">
        <thead>
          <tr><th className="muted small">true ↓ / predicted →</th>{cm.labels.map((l) => <th key={l}>{l}</th>)}</tr>
        </thead>
        <tbody>
          {cm.matrix.map((row, i) => (
            <tr key={i}>
              <th>{cm.labels[i]}</th>
              {row.map((n, j) => (
                <td key={j} className={i === j ? 'diag' : n ? 'off' : ''} style={{ ['--a' as any]: n / max }}>{n}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {perClass && (
        <table className="table compact">
          <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Eval images</th></tr></thead>
          <tbody>
            {Object.entries(perClass).map(([c, m]) => (
              <tr key={c}><td>{c}</td><td>{m.precision.toFixed(2)}</td><td>{m.recall.toFixed(2)}</td><td>{m.f1.toFixed(2)}</td><td>{m.support}</td></tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}

type Answer = { status: 'idle' | 'busy' | 'done' | 'error'; result?: VisionResult; error?: string }
const IDLE: Answer = { status: 'idle' }

export function VisionPlayground({ jobId, datasetId, task }: { jobId: string; datasetId: string; task: 'image_cls' | 'vlm_sft' }) {
  const [samples, setSamples] = useState<VisionSample[]>([])
  const [active, setActive] = useState<VisionSample | null>(null)
  const [upload, setUpload] = useState<string | null>(null) // data: URL of the user's own image
  const [prompt, setPrompt] = useState('')
  const [answers, setAnswers] = useState<Record<'base' | 'tuned', Answer>>({ base: IDLE, tuned: IDLE })
  const [error, setError] = useState<string | null>(null)
  const file = useRef<HTMLInputElement>(null)
  const isCls = task === 'image_cls'

  useEffect(() => {
    api.samples(jobId).then((s) => {
      const vs = s as unknown as VisionSample[]
      setSamples(vs)
      if (vs[0]) pick(vs[0])
    }).catch((e) => setError(e.message))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId])

  const pick = (s: VisionSample) => {
    setActive(s)
    setUpload(null)
    setPrompt(s.messages?.filter((m) => m.role === 'user').at(-1)?.content ?? '')
    setAnswers({ base: IDLE, tuned: IDLE })
  }

  const onFile = (f?: File) => {
    if (!f) return
    if (f.size > 10 * 1024 * 1024) return setError('Image is larger than 10 MB.')
    const r = new FileReader()
    r.onload = () => {
      setUpload(String(r.result))
      setActive(null)
      setAnswers({ base: IDLE, tuned: IDLE })
      if (!prompt && !isCls) setPrompt('Describe this image.')
    }
    r.readAsDataURL(f)
  }

  const run = async () => {
    setError(null)
    const variants: ('tuned' | 'base')[] = isCls ? ['tuned'] : ['tuned', 'base']
    setAnswers({ base: variants.includes('base') ? { status: 'busy' } : IDLE, tuned: { status: 'busy' } })
    for (const v of variants) { // one at a time: both share one loaded model
      try {
        const result = await api.vision(jobId, {
          sample_row: upload ? undefined : active?.row, image_b64: upload ?? undefined,
          prompt: isCls ? undefined : prompt, variant: v,
        })
        setAnswers((a) => ({ ...a, [v]: { status: 'done', result } }))
      } catch (e: any) {
        setAnswers((a) => ({ ...a, [v]: { status: 'error', error: e instanceof ApiError ? e.message : String(e) } }))
      }
    }
  }

  const src = upload ?? (active ? imageUrl(datasetId, active.image) : null)
  const busy = answers.tuned.status === 'busy' || answers.base.status === 'busy'

  return (
    <section className="card">
      <div className="card-head">
        <h2>Try it</h2>
        <span className="muted small">{isCls ? 'Classify held-out images, or your own' : 'Ask about held-out images, or your own: base vs fine-tuned'}</span>
      </div>
      {error && <div className="note bad">{error}</div>}
      <div className="thumbs pickable">
        {samples.map((s) => (
          <button key={s.row} className={`thumb ${active?.row === s.row ? 'selected' : ''}`} onClick={() => pick(s)}
            title={s.held_out ? 'Held out: never seen in training' : 'Training example (no eval split)'}>
            <img src={imageUrl(datasetId, s.image)} alt="" loading="lazy" />
          </button>
        ))}
        <button className="thumb add" onClick={() => file.current?.click()}>+ Your image</button>
        <input ref={file} type="file" hidden accept=".png,.jpg,.jpeg,.webp" onChange={(e) => onFile(e.target.files?.[0])} />
      </div>

      <div className="vision-try">
        <div className="vision-image">{src && <img src={src} alt="selected" />}</div>
        <div className="vision-side">
          {!isCls && (
            <label className="field">
              <span>Question</span>
              <textarea rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
            </label>
          )}
          <button className="primary" disabled={busy || !src || (!isCls && !prompt.trim())} onClick={run}>
            {busy ? 'Thinking… (first run loads the model)' : isCls ? 'Classify' : 'Ask both models'}
          </button>
          {active && (
            <div className="note">
              <b>{isCls ? 'True label' : 'Reference answer'}:</b> {active.reference}
              {active.held_out && <span className="muted small"> · held out</span>}
            </div>
          )}
          {isCls ? <Predictions a={answers.tuned} truth={upload ? null : active?.label ?? null} /> : (
            <div className="answers">
              {(['tuned', 'base'] as const).map((v) => (
                <div key={v} className={`answer ${v}`}>
                  <div className="answer-head">{v === 'tuned' ? 'Fine-tuned' : 'Base model'}</div>
                  <div className="answer-body">
                    {answers[v].status === 'busy' && <span className="muted">…</span>}
                    {answers[v].status === 'error' && <span className="bad-text">{answers[v].error}</span>}
                    {answers[v].result?.text}
                  </div>
                  {answers[v].result && <div className="muted small">{answers[v].result!.tokens} tokens · {(answers[v].result!.ms! / 1000).toFixed(1)}s</div>}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function Predictions({ a, truth }: { a: Answer; truth: string | null }) {
  if (a.status === 'busy') return <div className="muted">Classifying…</div>
  if (a.status === 'error') return <div className="note bad">{a.error}</div>
  if (!a.result?.predictions) return null
  const top = a.result.predictions[0]
  return (
    <div className="predictions">
      {truth && <div className={`note ${top.label === truth ? 'ok' : 'bad'}`}>{top.label === truth ? '✓ Correct' : `✕ Predicted ${top.label}`}</div>}
      {a.result.predictions.map((p) => (
        <div key={p.label} className="class-row">
          <span className="class-name">{p.label}</span>
          <span className="class-bar"><i style={{ width: `${100 * p.score}%` }} /></span>
          <span className="small">{(100 * p.score).toFixed(1)}%</span>
        </div>
      ))}
      <div className="muted small">{a.result.ms} ms</div>
    </div>
  )
}
