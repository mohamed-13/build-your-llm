// Dependency-free SVG line chart: training loss (line) and eval loss (dots + dashed line).

type Pt = [number, number]

export default function LossChart({ train, evalPts }: { train: Pt[]; evalPts: Pt[] }) {
  const W = 640, H = 240, L = 44, R = 12, T = 12, B = 28
  const all = [...train, ...evalPts]
  if (all.length === 0) return <div className="chart-empty muted">Waiting for the first training step…</div>

  const maxX = Math.max(...all.map((p) => p[0]), 1)
  const ys = all.map((p) => p[1])
  let lo = Math.min(...ys), hi = Math.max(...ys)
  const pad = (hi - lo) * 0.1 || 0.1
  lo = Math.max(0, lo - pad)
  hi += pad
  const x = (v: number) => L + ((W - L - R) * v) / maxX
  const y = (v: number) => T + (H - T - B) * (1 - (v - lo) / (hi - lo))
  const path = (pts: Pt[]) => pts.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(' ')
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => lo + f * (hi - lo))

  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Loss over training steps">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="grid" />
            <text x={L - 6} y={y(t) + 4} textAnchor="end" className="axis">{t.toFixed(2)}</text>
          </g>
        ))}
        <text x={W - R} y={H - 6} textAnchor="end" className="axis">step {maxX}</text>
        <text x={L} y={H - 6} className="axis">0</text>
        <path d={path(train)} className="line train" />
        {evalPts.length > 1 && <path d={path(evalPts)} className="line eval" />}
        {evalPts.map((p) => <circle key={`${p[0]}-${p[1]}`} cx={x(p[0])} cy={y(p[1])} r={4} className="dot-eval" />)}
        {train.length > 0 && <circle cx={x(train[train.length - 1][0])} cy={y(train[train.length - 1][1])} r={3.5} className="dot-train" />}
      </svg>
      <div className="legend">
        <span><i className="dot train" />Train loss</span>
        <span><i className="dot eval" />Eval loss (held-out rows)</span>
      </div>
    </div>
  )
}
