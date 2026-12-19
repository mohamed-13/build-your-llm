import Journey from '../components/Journey'
import { useEffect, useRef, useState } from 'react'
import { api, fmtBytes, fmtTime, type Dataset, type DatasetDetail } from '../api'
import { go } from '../App'
import { DataReportView, Preview } from '../components/DataReport'
import { ImagePreview } from '../components/Vision'
import type { ImagePreviewRow, TextPreviewRow } from '../api'

const TASK_LABEL: Record<string, string> = { text_sft: 'text', image_cls: 'image classes', vlm_sft: 'image + text' }

export default function Datasets() {
  const [list, setList] = useState<Dataset[]>([])
  const [open, setOpen] = useState<DatasetDetail | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [drag, setDrag] = useState(false)
  const input = useRef<HTMLInputElement>(null)

  const load = () => api.datasets().then(setList)
  useEffect(() => {
    load()
  }, [])

  const upload = async (file?: File) => {
    if (!file) return
    setBusy(true)
    setError(null)
    try {
      const d = await api.upload(file)
      setOpen(d)
      await load()
    } catch (e: any) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <Journey current="data" />
      <h1>Your data</h1>
      <p className="lead">
        Upload <code>.jsonl</code>, <code>.json</code>, <code>.csv</code> or <code>.parquet</code>. Each row is a chat (
        <code>messages</code>), an instruction (<code>instruction</code> + <code>output</code>), a <code>prompt</code> +{' '}
        <code>completion</code> pair, or raw <code>text</code>. For images upload a <code>.zip</code>: one folder per class
        (classification), or images plus a <code>data.jsonl</code> with <code>image</code>, <code>prompt</code>,{' '}
        <code>response</code> (vision-language). Everything is checked here for free before any GPU time is spent.
      </p>

      <div
        className={`drop ${drag ? 'over' : ''}`}
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDrag(true)
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDrag(false)
          upload(e.dataTransfer.files[0])
        }}
      >
        <input ref={input} type="file" hidden accept=".jsonl,.json,.csv,.parquet,.zip" onChange={(e) => upload(e.target.files?.[0])} />
        <div className="drop-title">{busy ? 'Uploading and checking…' : 'Drop a file here or click to choose'}</div>
        <div className="muted small">Up to 2 GB · stays on this machine until you launch a run</div>
      </div>
      {error && <div className="note bad">{error}</div>}

      {open && (
        <section className="card">
          <div className="card-head">
            <h2>{open.name}</h2>
            <div className="row">
              {open.report.ok && <button className="primary" onClick={() => go(`new?dataset=${open.id}`)}>Train a model with this →</button>}
              <button className="ghost" onClick={() => setOpen(null)}>Close</button>
            </div>
          </div>
          <DataReportView report={open.report} />
          {open.preview.length > 0 && ('image' in open.preview[0]
            ? <ImagePreview datasetId={open.id} rows={open.preview as ImagePreviewRow[]} />
            : <Preview rows={open.preview as TextPreviewRow[]} />)}
        </section>
      )}

      <section className="card">
        <h2>Your datasets</h2>
        {list.length === 0 ? (
          <p className="muted">No datasets yet. Try <code>trainer/examples/nl2mongo_chat.jsonl</code>, <code>shapes_cls.zip</code> or <code>shapes_vlm.zip</code> from the repo.</p>
        ) : (
          <table className="table">
            <thead>
              <tr><th>Name</th><th>Kind</th><th>Format</th><th>Rows</th><th>Size</th><th>Added</th><th /></tr>
            </thead>
            <tbody>
              {list.map((d) => (
                <tr key={d.id} className="clickable" onClick={() => api.dataset(d.id).then(setOpen)}>
                  <td>{d.name}</td>
                  <td className="muted">{TASK_LABEL[d.task ?? 'text_sft']}</td>
                  <td>{d.ok ? <span className="pill ok">{d.format}</span> : <span className="pill bad">invalid</span>}</td>
                  <td>{d.usable_rows ?? '–'}</td>
                  <td>{fmtBytes(d.size_bytes)}</td>
                  <td className="muted">{fmtTime(d.created)}</td>
                  <td>
                    <button
                      className="ghost small"
                      onClick={async (e) => {
                        e.stopPropagation()
                        if (confirm(`Delete ${d.name}? This removes the uploaded file.`)) {
                          await api.deleteDataset(d.id)
                          if (open?.id === d.id) setOpen(null)
                          load()
                        }
                      }}
                    >
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  )
}
