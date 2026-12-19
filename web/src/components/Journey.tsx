export type Step = 'data' | 'model' | 'train' | 'try' | 'export'

const STEPS: { key: Step; label: string; hint: string; href?: string; target?: string }[] = [
  { key: 'data', label: 'Data', hint: 'upload & check', href: '#/datasets' },
  { key: 'model', label: 'Model', hint: 'model, method, GPU', href: '#/new' },
  { key: 'train', label: 'Train', hint: 'live progress', target: 'train' },
  { key: 'try', label: 'Try', hint: 'test on new examples', target: 'try' },
  { key: 'export', label: 'Export', hint: 'download or push', target: 'export' },
]

/** Where you are in the whole job: Data → Model → Train → Try → Export.
 *  On a run's page, steps 3-5 jump to that part of the page; elsewhere they are not reachable yet. */
export default function Journey({ current, onRunPage = false, done = false }: { current: Step; onRunPage?: boolean; done?: boolean }) {
  const at = STEPS.findIndex((s) => s.key === current)
  return (
    <nav className="journey" aria-label="Steps">
      {STEPS.map((s, i) => {
        const state = i < at || (done && i === at) ? 'done' : i === at ? 'now' : 'next'
        const body = (
          <>
            <span className="journey-n">{state === 'done' ? '✓' : i + 1}</span>
            <span className="journey-text">
              <b>{s.label}</b>
              <span>{s.hint}</span>
            </span>
          </>
        )
        const cls = `journey-step ${state}`
        const aria = state === 'now' ? { 'aria-current': 'step' as const } : {}
        if (s.href) return <a key={s.key} className={cls} href={s.href} {...aria}>{body}</a>
        if (onRunPage && s.target)
          return (
            <button key={s.key} type="button" className={cls} {...aria}
              onClick={() => document.getElementById(s.target!)?.scrollIntoView({ block: 'start' })}>
              {body}
            </button>
          )
        return <span key={s.key} className={`${cls} off`} {...aria}>{body}</span>
      })}
    </nav>
  )
}
