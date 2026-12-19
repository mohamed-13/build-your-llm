import { useEffect, useState } from 'react'
import { ApiError } from '../api'

type Status = {
  task: { action: string; kind: string | null; state: 'running' | 'done' | 'failed'; message: string; url: string | null } | null
  available: { adapter: boolean; merged: boolean; model: boolean }
  hf_token: boolean
}

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined })
  const data = await r.json()
  if (!r.ok) throw new ApiError(r.status, data)
  return data
}

export default function ExportCard({ jobId, method, baseModel }: { jobId: string; method: string; baseModel: string }) {
  const [s, setS] = useState<Status | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [repo, setRepo] = useState(`your-username/${baseModel.split('/').pop()?.toLowerCase()}-ft`)
  const [kind, setKind] = useState(method === 'full' ? 'model' : 'adapter')
  const [isPrivate, setPrivate] = useState(true)
  const [confirmPublic, setConfirmPublic] = useState(false)

  const load = () => req<Status>('GET', `/api/jobs/${jobId}/export`).then(setS).catch((e) => setError(e.message))
  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId])
  useEffect(() => {
    if (s?.task?.state !== 'running') return
    const t = setInterval(load, 1500)
    return () => clearInterval(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s?.task?.state])

  const start = async (body: Record<string, unknown>) => {
    setError(null)
    try {
      setS(await req<Status>('POST', `/api/jobs/${jobId}/export`, body))
    } catch (e: any) {
      setError(e.message)
    }
  }

  if (!s) return null
  const running = s.task?.state === 'running'
  const isLora = method !== 'full'

  return (
    <section className="card export-card" id="export">
      <div className="card-head">
        <h2>Happy with it? Take your model with you</h2>
        <span className="muted small">Nothing leaves this machine unless you push it.</span>
      </div>
      <div className="export-grid">
        <div className="export-item">
          <b>{isLora ? 'LoRA adapter' : 'Fine-tuned model'}</b>
          <div className="muted small">{isLora ? `Small file (MBs). Loads on top of ${baseModel}.` : 'The full model, ready to use.'}</div>
          <a className="button primary" href={`/api/jobs/${jobId}/download?kind=${isLora ? 'adapter' : 'model'}`}>Download {isLora ? 'adapter' : 'model'} (.zip)</a>
        </div>
        {isLora && (
          <div className="export-item">
            <b>Merged model</b>
            <div className="muted small">Adapter baked into the base model: one standalone 16-bit model that runs without PEFT.</div>
            {s.available.merged ? (
              <a className="button" href={`/api/jobs/${jobId}/download?kind=merged`}>Download .zip</a>
            ) : (
              <button disabled={running} onClick={() => start({ action: 'merge' })}>Build merged model</button>
            )}
          </div>
        )}
        <div className="export-item wide">
          <b>Push to your Hugging Face account</b>
          <div className="muted small">Uploads to your own repository with an auto-generated model card (base model, data, settings, metrics).</div>
          {!s.hf_token ? (
            <div className="note warn">! Add a Hugging Face token with write access in <a href="#/settings">Settings</a> first.</div>
          ) : (
            <>
              <div className="grid2">
                <label className="field"><span>Repository</span><input value={repo} onChange={(e) => setRepo(e.target.value.trim())} /></label>
                <label className="field"><span>What</span>
                  <select value={kind} onChange={(e) => setKind(e.target.value)}>
                    {isLora && <option value="adapter">Adapter</option>}
                    {isLora && <option value="merged" disabled={!s.available.merged}>Merged model{s.available.merged ? '' : ' (build it first)'}</option>}
                    {!isLora && <option value="model">Model</option>}
                  </select>
                </label>
              </div>
              <label className="field check"><input type="checkbox" checked={isPrivate} onChange={(e) => { setPrivate(e.target.checked); setConfirmPublic(false) }} /><span>Private repository (recommended)</span></label>
              {!isPrivate && (
                <label className="approve"><input type="checkbox" checked={confirmPublic} onChange={(e) => setConfirmPublic(e.target.checked)} />
                  <span>I understand anyone on the internet will be able to download this model. My training data is not uploaded, but the model may have memorised parts of it.</span>
                </label>
              )}
              <div className="row">
                <button className="primary" disabled={running || !repo.includes('/') || repo.startsWith('your-username/') || (!isPrivate && !confirmPublic)}
                  onClick={() => start({ action: 'push', kind, repo_id: repo, private: isPrivate })}>
                  Push to Hugging Face
                </button>
                {repo.startsWith('your-username/') && <span className="muted small">Replace “your-username” with your Hugging Face username.</span>}
              </div>
            </>
          )}
        </div>
      </div>
      {s.task && (
        <div className={`note ${s.task.state === 'failed' ? 'bad' : s.task.state === 'done' ? 'ok' : ''}`}>
          {s.task.state === 'running' ? '⏳ ' : s.task.state === 'done' ? '✓ ' : '✕ '}
          {s.task.message} {s.task.url && <a href={s.task.url} target="_blank" rel="noreferrer">{s.task.url}</a>}
        </div>
      )}
      {error && <div className="note bad">{error}</div>}
    </section>
  )
}
