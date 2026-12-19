import type { DataReport, Message } from '../api'
import { ClassCounts } from './Vision'

export function DataReportView({ report }: { report: DataReport }) {
  return (
    <div className="report">
      <div className="stats">
        <Stat label="Format" value={report.format ?? '—'} />
        <Stat label="Usable rows" value={`${report.usable_rows} / ${report.total_rows}`} />
        <Stat label="Train / eval" value={`${report.train_rows} / ${report.eval_rows}`} />
        {report.token_stats?.median != null && <Stat label={report.task === 'vlm_sft' ? 'Tokens incl. image (median / max)' : 'Tokens (median / max)'} value={`${report.token_stats.median} / ${report.token_stats.max}`} />}
        {report.vision?.classes && <Stat label="Classes" value={String(Object.keys(report.vision.classes).length)} />}
        {report.vision?.image_size && <Stat label="Image size (median)" value={`${report.vision.image_size.median[0]}×${report.vision.image_size.median[1]}`} />}
        <Stat label="Duplicates" value={String(report.duplicates)} />
      </div>
      {report.vision?.classes && <ClassCounts classes={report.vision.classes} />}
      {report.errors.map((m) => <div key={m} className="note bad">✕ {m}</div>)}
      {report.warnings.map((m) => <div key={m} className="note warn">! {m}</div>)}
      {report.info.map((m) => <div key={m} className="note">i {m}</div>)}
      {report.dropped.length > 0 && (
        <details className="dropped">
          <summary>{report.dropped_count} dropped rows</summary>
          <ul>
            {report.dropped.map((d) => (
              <li key={d.row}>Row {d.row}: {d.reason}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
    </div>
  )
}

export function Preview({ rows }: { rows: { row: number; messages: Message[] | null; text: string | null }[] }) {
  return (
    <div className="preview">
      <div className="muted small">First {rows.length} rows, as the model will see them. Highlighted replies are what it learns.</div>
      {rows.map((r) => (
        <div key={r.row} className="chat">
          <div className="chat-row">Row {r.row}</div>
          {r.messages
            ? r.messages.map((m, i) => (
                <div key={i} className={`bubble ${m.role}`}>
                  <span className="role">{m.role}</span>
                  {m.content}
                </div>
              ))
            : <div className="bubble assistant"><span className="role">text</span>{r.text}</div>}
        </div>
      ))}
    </div>
  )
}
