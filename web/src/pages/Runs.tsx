import { useEffect, useState } from 'react'
import { api, fmtTime, type Job } from '../api'
import { go } from '../App'

export const STATE_CLASS: Record<string, string> = {
  succeeded: 'ok', failed: 'bad', cancelled: 'muted', training: 'live', evaluating: 'live', saving: 'live',
  loading_model: 'live', provisioning: 'live', staging: 'live', queued: 'live',
}

export default function Runs() {
  const [jobs, setJobs] = useState<Job[] | null>(null)
  useEffect(() => {
    const load = () => api.jobs().then(setJobs)
    load()
    const t = setInterval(load, 3000)
    return () => clearInterval(t)
  }, [])

  return (
    <>
      <div className="title-row">
        <h1>My models</h1>
        <button className="primary" onClick={() => go('new')}>+ Train a model</button>
      </div>
      {jobs === null ? <div className="muted">Loading…</div> : jobs.length === 0 ? (
        <section className="card empty">
          <h2>No models yet</h2>
          <p className="muted">Upload a dataset, pick a model, check the plan, and start. Tiny models train on this laptop's CPU in about a minute.</p>
          <div className="row"><button className="primary" onClick={() => go('datasets')}>Upload a dataset</button></div>
        </section>
      ) : (
        <section className="card">
          <table className="table">
            <thead><tr><th>Model</th><th>Status</th><th>Where</th><th>Eval</th><th>Started</th></tr></thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.id} className="clickable" onClick={() => go(`runs/${j.id}`)}>
                  <td><b>{j.name}</b><div className="muted small">{j.base_model}{j.task && j.task !== 'text_sft' ? ` · ${j.task === 'image_cls' ? 'image classes' : 'vision-language'}` : ''}</div></td>
                  <td><span className={`pill ${STATE_CLASS[j.state] ?? ''}`}>{j.state.replace('_', ' ')}</span></td>
                  <td>{j.backend === 'modal' ? `Modal · ${j.gpu}` : j.backend === 'runpod' ? `RunPod · ${(j.gpu ?? '').replace('NVIDIA ', '')}` : 'This machine'}</td>
                  <td>{j.summary?.eval_accuracy != null ? `${(100 * j.summary.eval_accuracy).toFixed(1)}% acc` : j.summary?.eval_loss != null ? j.summary.eval_loss.toFixed(3) : '–'}</td>
                  <td className="muted">{fmtTime(j.created)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  )
}
