import { useEffect, useState } from 'react'
import Datasets from './pages/Datasets'
import NewRun from './pages/NewRun'
import RunDetail from './pages/RunDetail'
import Runs from './pages/Runs'
import Settings from './pages/Settings'
import Benchmark from './pages/Benchmark'
import { DEMO } from './demo'
import { api } from './api'

const REPO = 'https://github.com/mohamed-13/build-your-llm'

// Tiny hash router: #/runs, #/runs/<id>, #/new?dataset=<id>, #/datasets, #/settings
export function useRoute(): [string[], URLSearchParams] {
  const read = () => {
    const [path, query] = window.location.hash.replace(/^#\/?/, '').split('?')
    return [path ? path.split('/') : ['runs'], new URLSearchParams(query ?? '')] as [string[], URLSearchParams]
  }
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const on = () => setRoute(read())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return route
}

export const go = (path: string) => {
  window.location.hash = `#/${path}`
}

const ICONS: Record<string, string> = {
  runs: 'M4 6h16M4 12h16M4 18h10',
  new: 'M12 5v14M5 12h14',
  datasets: 'M4 6c0-1.1 3.6-2 8-2s8 .9 8 2-3.6 2-8 2-8-.9-8-2zm0 0v12c0 1.1 3.6 2 8 2s8-.9 8-2V6M4 12c0 1.1 3.6 2 8 2s8-.9 8-2',
  benchmark: 'M5 20V10M12 20V4M19 20v-7',
  settings: 'M12 15a3 3 0 100-6 3 3 0 000 6zM19 12a7 7 0 00-.1-1.2l2-1.6-2-3.4-2.4 1a7 7 0 00-2-1.2L14 3h-4l-.5 2.6a7 7 0 00-2 1.2l-2.4-1-2 3.4 2 1.6a7 7 0 000 2.4l-2 1.6 2 3.4 2.4-1a7 7 0 002 1.2L10 21h4l.5-2.6a7 7 0 002-1.2l2.4 1 2-3.4-2-1.6c.1-.4.1-.8.1-1.2z',
}

const NAV = [
  { key: 'runs', label: 'My models' },
  { key: 'new', label: 'Train a model' },
  { key: 'datasets', label: 'Data' },
  { key: 'benchmark', label: 'Benchmark' },
  { key: 'settings', label: 'Settings' },
]

function Icon({ d }: { d: string }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={d} />
    </svg>
  )
}

/** Which compute this install can use, for the sidebar. */
function useCompute(): string[] | null {
  const [lines, setLines] = useState<string[] | null>(null)
  useEffect(() => {
    if (DEMO) return
    Promise.all([api.settings(), api.health()])
      .then(([s, h]) => {
        const modal = s.secrets.modal_token_id?.set || s.modal_machine_login
        setLines([
          modal ? 'Modal connected' : 'Modal not connected',
          h.local_gpu_gb ? `this machine · ${h.local_gpu_gb} GB GPU` : 'this machine · CPU',
        ])
      })
      .catch(() => setLines(null))
  }, [])
  return lines
}

export default function App() {
  const [[page, id], query] = useRoute()
  const compute = useCompute()
  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="#/runs" style={{ textDecoration: 'none' }}>
          <img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" width={22} height={22} />
          <span className="brand-name">byollm</span>
          <span className="brand-sub">v1.0</span>
        </a>
        <nav>
          {NAV.map((n) => (
            <a key={n.key} href={`#/${n.key}`} className={page === n.key ? 'active' : ''}>
              <span className="nav-icon"><Icon d={ICONS[n.key]} /></span>
              {n.label}
            </a>
          ))}
        </nav>
        <div className="sidebar-foot">
          {DEMO ? (
            <><div className="status"><i />demo · recorded runs</div><a href={REPO}>Install it</a> to train on your own compute.</>
          ) : compute ? (
            <><div className="status"><i style={compute[0].startsWith('Modal connected') ? undefined : { background: 'var(--faint)' }} />{compute[0]}</div>{compute[1]}</>
          ) : (
            'Self-hosted · keys and data stay on this machine and your own cloud.'
          )}
        </div>
      </aside>
      <main className="content">
        {DEMO && (
          <div className="demo-banner">
            <b>Live demo with recorded runs.</b> Every screen is the real app; training, uploads and settings are disabled.{' '}
            <a href={REPO}>Self-host it with one command →</a>
          </div>
        )}
        {page === 'runs' && !id && <Runs />}
        {page === 'runs' && id && <RunDetail id={id} />}
        {page === 'new' && <NewRun initialDataset={query.get('dataset') ?? undefined} />}
        {page === 'datasets' && <Datasets />}
        {page === 'settings' && <Settings />}
        {page === 'benchmark' && <Benchmark />}
      </main>
    </div>
  )
}
