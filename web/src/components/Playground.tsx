import { useEffect, useRef, useState } from 'react'
import { ApiError, samples as fetchSamples, streamChat, type Message, type Sample } from '../api'

type Variant = 'base' | 'tuned'
type Answer = { text: string; status: 'idle' | 'waiting' | 'streaming' | 'done' | 'error'; stats?: string; error?: string }
const EMPTY: Answer = { text: '', status: 'idle' }

export default function Playground({ jobId, systemPrompt, modelLabel }: { jobId: string; systemPrompt?: string | null; modelLabel: string }) {
  const [samples, setSamples] = useState<Sample[]>([])
  const [active, setActive] = useState<Sample | null>(null)
  const [system, setSystem] = useState(systemPrompt ?? '')
  const [prompt, setPrompt] = useState('')
  const [maxTokens, setMaxTokens] = useState(200)
  const [temperature, setTemperature] = useState(0)
  const [answers, setAnswers] = useState<Record<Variant, Answer>>({ base: EMPTY, tuned: EMPTY })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const abort = useRef<AbortController | null>(null)

  useEffect(() => {
    fetchSamples(jobId)
      .then((s) => {
        setSamples(s)
        if (s[0]) pick(s[0])
      })
      .catch((e) => setError(e.message))
    return () => abort.current?.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId])

  const pick = (s: Sample) => {
    setActive(s)
    const sys = s.messages.find((m) => m.role === 'system')
    setSystem(sys?.content ?? systemPrompt ?? '')
    setPrompt(s.messages.filter((m) => m.role !== 'system').at(-1)?.content ?? '')
    setAnswers({ base: EMPTY, tuned: EMPTY })
  }

  const conversation = (): Message[] => {
    // Keep earlier turns of a multi-turn sample; the last user turn is whatever is in the box.
    const earlier = active ? active.messages.filter((m) => m.role !== 'system').slice(0, -1) : []
    const msgs: Message[] = system.trim() ? [{ role: 'system', content: system.trim() }] : []
    return [...msgs, ...earlier, { role: 'user', content: prompt.trim() }]
  }

  const run = async () => {
    if (!prompt.trim()) return
    abort.current?.abort()
    const ctrl = new AbortController()
    abort.current = ctrl
    setBusy(true)
    setError(null)
    setAnswers({ base: { ...EMPTY, status: 'waiting' }, tuned: { ...EMPTY, status: 'waiting' } })
    const messages = conversation()
    // Fine-tuned first (that's what you came to see), then the base model, on the same prompt.
    for (const variant of ['tuned', 'base'] as Variant[]) {
      try {
        await streamChat(jobId, { messages, variant, max_new_tokens: maxTokens, temperature }, (e) => {
          setAnswers((a) => {
            const cur = a[variant]
            if (e.type === 'token') return { ...a, [variant]: { ...cur, text: cur.text + e.text, status: 'streaming' } }
            if (e.type === 'done') return { ...a, [variant]: { ...cur, status: 'done', stats: `${e.tokens} tokens · ${e.seconds}s` } }
            return { ...a, [variant]: { ...cur, status: 'error', error: e.message } }
          })
        }, ctrl.signal)
      } catch (e: any) {
        if (ctrl.signal.aborted) return
        const msg = e instanceof ApiError ? e.message : String(e)
        setAnswers((a) => ({ ...a, [variant]: { ...a[variant], status: 'error', error: msg } }))
        if (e instanceof ApiError) break // same problem for both columns (e.g. model too big for CPU)
      }
    }
    setBusy(false)
  }

  return (
    <section className="card playground">
      <div className="card-head">
        <h2>Compare: base vs fine-tuned</h2>
        <span className="muted small">{modelLabel}</span>
      </div>
      <p className="muted small">
        Same prompt, same settings, two models. The first answer loads the model into memory (a few seconds); later answers are faster.
      </p>
      {error && <div className="note bad">{error}</div>}

      {samples.length > 0 && (
        <div className="samples">
          <span className="muted small">{samples[0].held_out ? 'Held-out rows (never trained on):' : 'Training rows (no eval split):'}</span>
          {samples.map((s) => (
            <button key={s.row} className={`chip ${active?.row === s.row ? 'selected' : ''}`} title={s.messages.at(-1)?.content} onClick={() => pick(s)}>
              Row {s.row}
            </button>
          ))}
          <button className="chip" onClick={() => { setActive(null); setPrompt(''); setAnswers({ base: EMPTY, tuned: EMPTY }) }}>
            Write my own
          </button>
        </div>
      )}

      <label className="field">
        <span>System prompt</span>
        <input value={system} onChange={(e) => setSystem(e.target.value)} placeholder="(none)" />
      </label>
      <label className="field">
        <span>Your message</span>
        <textarea rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run() }}
          placeholder="Ask something your data is about…" />
      </label>
      <div className="row">
        <button className="primary" disabled={busy || !prompt.trim()} onClick={run}>{busy ? 'Generating…' : 'Compare answers'}</button>
        <label className="inline">Max tokens <input type="number" min={1} max={512} value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))} /></label>
        <label className="inline">Temperature <input type="number" min={0} max={2} step={0.1} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} /></label>
        <span className="muted small">0 = deterministic, best for comparing · Ctrl+Enter to run</span>
      </div>

      <div className={`answers ${active?.reference ? 'three' : ''}`}>
        <AnswerCol title="Fine-tuned" tone="tuned" a={answers.tuned} />
        <AnswerCol title="Base model" tone="base" a={answers.base} />
        {active?.reference && (
          <div className="answer reference">
            <div className="answer-head"><b>Reference answer</b><span className="muted small">from your data</span></div>
            <div className="answer-body">{active.reference}</div>
          </div>
        )}
      </div>
    </section>
  )
}

function AnswerCol({ title, tone, a }: { title: string; tone: string; a: Answer }) {
  return (
    <div className={`answer ${tone}`}>
      <div className="answer-head">
        <b>{title}</b>
        <span className="muted small">{a.status === 'waiting' ? 'waiting…' : a.status === 'streaming' ? 'writing…' : a.stats ?? ''}</span>
      </div>
      <div className="answer-body">
        {a.status === 'error' ? <span className="bad-text">{a.error}</span> : a.text || <span className="muted">{a.status === 'idle' ? 'Press “Compare answers”.' : ''}</span>}
        {a.status === 'streaming' && <span className="caret" />}
      </div>
    </div>
  )
}
