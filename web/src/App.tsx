import { useEffect, useState } from 'react'
import Datasets from './pages/Datasets'
import NewRun from './pages/NewRun'
import RunDetail from './pages/RunDetail'
import Runs from './pages/Runs'
import Settings from './pages/Settings'
import Benchmark from './pages/Benchmark'
import { DEMO } from './demo'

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

const NAV = [
  { key: 'runs', label: 'Runs', icon: '▤' },
  { key: 'new', label: 'New fine-tune', icon: '+' },
  { key: 'datasets', label: 'Datasets', icon: '◫' },
  { key: 'settings', label: 'Settings', icon: '⚙' },
  { key: 'benchmark', label: 'Benchmark', icon: '◷' },
]

export default function App() {
  const [[page, id], query] = useRoute()
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" width={26} height={26} />
          <div>
            <div className="brand-name">Build Your LLM</div>
            <div className="brand-sub">your data · your compute</div>
          </div>
        </div>
        <nav>
          {NAV.map((n) => (
            <a key={n.key} href={`#/${n.key}`} className={page === n.key ? 'active' : ''}>
              <span className="nav-icon">{n.icon}</span>
              {n.label}
            </a>
          ))}
        </nav>
        <div className="sidebar-foot">
          {DEMO ? <>Read-only demo of recorded runs. <a href={REPO}>Install it</a> to train on your own compute.</> : 'Self-hosted · keys and data stay on this machine and your own cloud.'}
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
