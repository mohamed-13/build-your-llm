import { useEffect, useState } from 'react'
import Datasets from './pages/Datasets'
import NewRun from './pages/NewRun'
import RunDetail from './pages/RunDetail'
import Runs from './pages/Runs'
import Settings from './pages/Settings'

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
]

export default function App() {
  const [[page, id], query] = useRoute()
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <img src="/favicon.svg" alt="" width={26} height={26} />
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
        <div className="sidebar-foot">Self-hosted · keys and data stay on this machine and your own cloud.</div>
      </aside>
      <main className="content">
        {page === 'runs' && !id && <Runs />}
        {page === 'runs' && id && <RunDetail id={id} />}
        {page === 'new' && <NewRun initialDataset={query.get('dataset') ?? undefined} />}
        {page === 'datasets' && <Datasets />}
        {page === 'settings' && <Settings />}
      </main>
    </div>
  )
}
