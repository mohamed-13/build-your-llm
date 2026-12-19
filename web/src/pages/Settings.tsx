import { useEffect, useState } from 'react'
import { api } from '../api'

type Settings = Awaited<ReturnType<typeof api.settings>>

export default function Settings() {
  const [s, setS] = useState<Settings | null>(null)
  const [runpodOn, setRunpodOn] = useState(false)
  const [draft, setDraft] = useState<Record<string, string>>({})
  const [result, setResult] = useState<Record<string, { ok: boolean; detail: string } | 'testing'>>({})

  const load = () => api.settings().then(setS)
  useEffect(() => {
    load()
    api.health().then((h) => setRunpodOn(!!h.features?.runpod))
  }, [])

  const save = async (names: string[]) => {
    const values: Record<string, string> = {}
    names.forEach((n) => draft[n] && (values[n] = draft[n]))
    if (Object.keys(values).length) await api.saveSecrets(values)
    setDraft({})
    await load()
  }
  const remove = async (names: string[]) => {
    await api.saveSecrets(Object.fromEntries(names.map((n) => [n, null])))
    await load()
  }
  const test = async (p: 'modal' | 'huggingface' | 'runpod') => {
    setResult((r) => ({ ...r, [p]: 'testing' }))
    const res = await api.test(p).catch((e) => ({ ok: false, detail: String(e.message) }))
    setResult((r) => ({ ...r, [p]: res }))
  }

  if (!s) return <div className="muted">Loading…</div>
  const field = (name: string, placeholder: string) => (
    <label className="field" key={name}>
      <span>{s.secrets[name].label}</span>
      <input
        type="password"
        autoComplete="off"
        placeholder={s.secrets[name].set ? `Saved ${s.secrets[name].hint}` : placeholder}
        value={draft[name] ?? ''}
        onChange={(e) => setDraft({ ...draft, [name]: e.target.value })}
      />
    </label>
  )
  const status = (p: 'modal' | 'huggingface' | 'runpod') => {
    const r = result[p]
    if (!r) return null
    if (r === 'testing') return <div className="note">Testing…</div>
    return <div className={`note ${r.ok ? 'ok' : 'bad'}`}>{r.ok ? '✓ ' : '✕ '}{r.detail}</div>
  }

  return (
    <>
      <h1>Settings</h1>
      <p className="lead">
        Connect the compute you already pay for. Keys are encrypted and stored only in this app's local database. They are never
        shown again and are only passed to the training process that needs them.
      </p>

      <section className="card">
        <div className="card-head">
          <h2>Modal (cloud GPUs)</h2>
          <span className={`pill ${s.secrets.modal_token_id.set || s.modal_machine_login ? 'ok' : ''}`}>
            {s.secrets.modal_token_id.set ? 'Token saved' : s.modal_machine_login ? "Using this machine's login" : 'Not connected'}
          </span>
        </div>
        <p className="muted small">
          Create a token at modal.com → Settings → API tokens. Training runs and bills in <b>your</b> Modal workspace. If you
          already ran <code>modal token new</code> on this machine, you can leave these empty.
        </p>
        <div className="grid2">
          {field('modal_token_id', 'ak-…')}
          {field('modal_token_secret', 'as-…')}
        </div>
        <div className="row">
          <button className="primary" onClick={() => save(['modal_token_id', 'modal_token_secret'])}>Save</button>
          <button onClick={() => test('modal')}>Test connection</button>
          {s.secrets.modal_token_id.set && <button className="ghost" onClick={() => remove(['modal_token_id', 'modal_token_secret'])}>Remove</button>}
        </div>
        {status('modal')}
      </section>

      {runpodOn && <section className="card">
        <div className="card-head">
          <h2>RunPod (cloud GPUs)</h2>
          <span className={`pill ${s.secrets.runpod_api_key.set ? 'ok' : ''}`}>{s.secrets.runpod_api_key.set ? 'Key saved' : 'Not connected'}</span>
        </div>
        <p className="muted small">
          Create a key at runpod.io → Settings → API Keys. Each run creates one GPU pod in <b>your</b> account and terminates it when the
          run ends; pods also carry an automatic stop deadline as a safety net. Your key stays on this machine and is never sent to the pod.
        </p>
        {field('runpod_api_key', 'rpa_…')}
        <div className="row">
          <button className="primary" onClick={() => save(['runpod_api_key'])}>Save</button>
          <button onClick={() => test('runpod')}>Test connection</button>
          {s.secrets.runpod_api_key.set && <button className="ghost" onClick={() => remove(['runpod_api_key'])}>Remove</button>}
        </div>
        {status('runpod')}
      </section>}

      <section className="card">
        <div className="card-head">
          <h2>Hugging Face</h2>
          <span className={`pill ${s.secrets.hf_token.set ? 'ok' : ''}`}>{s.secrets.hf_token.set ? 'Token saved' : 'Optional'}</span>
        </div>
        <p className="muted small">
          Needed only for gated models (such as Llama) and for pushing results to your account. Use a fine-grained token with the
          least access you need.
        </p>
        {field('hf_token', 'hf_…')}
        <div className="row">
          <button className="primary" onClick={() => save(['hf_token'])}>Save</button>
          <button onClick={() => test('huggingface')}>Test token</button>
          {s.secrets.hf_token.set && <button className="ghost" onClick={() => remove(['hf_token'])}>Remove</button>}
        </div>
        {status('huggingface')}
      </section>

      <section className="card muted-card">
        <h2>Coming next</h2>
        <p className="muted small">Next version (v1.1): RunPod. Later: your own GPU box (via the agent) and editable GPU prices.</p>
      </section>
    </>
  )
}
