import { useMemo, useState } from 'react'
import { CalendarDays, Download, FileAudio2, Search, SlidersHorizontal } from 'lucide-react'
import { DemoNotice, EmptyState, PageHeading, Panel, StatusBadge } from '../components/UI'

const demoRows = [
  { id: 1, file: 'team-briefing.wav', date: '09 Dec 2026 · 10:42 AM', kind: 'Meeting audio', verdict: 'REAL', confidence: '94%', duration: '00:18', source: 'Upload' },
  { id: 2, file: 'voice-message-08.mp3', date: '09 Dec 2026 · 9:18 AM', kind: 'Voice message', verdict: 'UNCERTAIN', confidence: '—', duration: '00:07', source: 'Upload' },
  { id: 3, file: 'support-call.wav', date: '08 Dec 2026 · 4:06 PM', kind: 'Call recording', verdict: 'FAKE', confidence: '91%', duration: '00:32', source: 'Microphone' },
  { id: 4, file: 'project-update.wav', date: '08 Dec 2026 · 11:31 AM', kind: 'Voice message', verdict: 'REAL', confidence: '97%', duration: '00:12', source: 'Upload' },
  { id: 5, file: 'unknown-caller.m4a', date: '07 Dec 2026 · 3:54 PM', kind: 'Call recording', verdict: 'UNCERTAIN', confidence: '—', duration: '00:21', source: 'Upload' },
  { id: 6, file: 'account-change.wav', date: '07 Dec 2026 · 1:02 PM', kind: 'Voice message', verdict: 'FAKE', confidence: '88%', duration: '00:09', source: 'Microphone' },
  { id: 7, file: 'standup-notes.flac', date: '06 Dec 2026 · 9:25 AM', kind: 'Meeting audio', verdict: 'REAL', confidence: '96%', duration: '00:25', source: 'Upload' },
]

export default function History() {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('ALL')
  const [page, setPage] = useState(1)
  const filtered = useMemo(() => demoRows.filter(row => (filter === 'ALL' || row.verdict === filter) && `${row.file} ${row.kind} ${row.source}`.toLowerCase().includes(query.toLowerCase())), [filter, query])
  const pageRows = filtered.slice((page - 1) * 5, page * 5)
  return <div>
    <PageHeading eyebrow="AUDIT TRAIL" title="Detection history" description="Browse prior analysis activity. Current records are illustrative demo content." action={<button className="btn btn-outline btn-sm" onClick={() => window.alert('Demo records are not exportable history.')}><Download size={15} /> Export</button>} />
    <DemoNotice>Every row below is demo data. No detection history is being loaded from the backend.</DemoNotice>
    <Panel title="Analysis records" subtitle={`${filtered.length} demo records`} className="history-panel">
      <div className="table-toolbar"><label className="history-search"><Search size={16} /><input value={query} onChange={event => { setQuery(event.target.value); setPage(1) }} placeholder="Search file, type, or source…" /></label><label className="filter-select"><SlidersHorizontal size={15} /><select value={filter} onChange={event => { setFilter(event.target.value); setPage(1) }}><option value="ALL">All results</option><option value="REAL">REAL</option><option value="FAKE">FAKE</option><option value="UNCERTAIN">UNCERTAIN</option></select></label><button className="filter-date" onClick={() => window.alert('Date filtering will be available with connected history data.')}><CalendarDays size={15} /> Date range</button></div>
      {pageRows.length ? <><div className="table-wrap"><table className="data-table history-table"><thead><tr><th>FILE NAME</th><th>ANALYSED</th><th>TYPE</th><th>RESULT</th><th>CONFIDENCE</th><th>DURATION</th><th>SOURCE</th></tr></thead><tbody>{pageRows.map(row => <tr key={row.id}><td><span className="file-cell"><span className="table-file-icon"><FileAudio2 size={16} /></span><b>{row.file}</b></span></td><td>{row.date}</td><td>{row.kind}</td><td><StatusBadge status={row.verdict} /></td><td>{row.confidence}</td><td>{row.duration}</td><td><span className="source-tag">{row.source}</span></td></tr>)}</tbody></table></div><div className="table-pagination"><span>Showing {Math.min((page - 1) * 5 + 1, filtered.length)}–{Math.min(page * 5, filtered.length)} of {filtered.length} demo records</span><div><button disabled={page === 1} onClick={() => setPage(page - 1)}>Previous</button><button disabled={page * 5 >= filtered.length} onClick={() => setPage(page + 1)}>Next</button></div></div></> : <EmptyState icon={Search} title="No matching demo records" body="Try a different filename, source, or result filter." action={<button className="btn btn-outline btn-sm" onClick={() => { setQuery(''); setFilter('ALL') }}>Clear filters</button>} />}
    </Panel>
    <p className="history-footnote">History, retention, and export behavior will depend on the connected API and the project's data-handling policy.</p>
  </div>
}
