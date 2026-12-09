import { useEffect, useMemo, useState } from 'react'
import { Download, FileAudio2, Search, SlidersHorizontal } from 'lucide-react'
import { DemoNotice, EmptyState, PageHeading, Panel, StatusBadge } from '../components/UI'
import { getHistory } from '../services/api'

export default function History() {
  const [rows, setRows] = useState([])
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('ALL')
  const [error, setError] = useState('')
  useEffect(() => { getHistory({ limit: 500 }).then(data => setRows(data.records || [])).catch(cause => setError(cause?.response?.data?.detail || cause.message || 'Could not load analysis history.')) }, [])
  const filtered = useMemo(() => rows.filter(row => (filter === 'ALL' || row.prediction === filter) && `${row.filename} ${row.analysis_type} ${row.security_decision || ''}`.toLowerCase().includes(query.toLowerCase())), [rows, filter, query])
  function exportRows() {
    const columns = ['time', 'filename', 'analysis_type', 'prediction', 'confidence', 'duration_sec', 'security_decision']
    const csv = [columns.join(','), ...filtered.map(row => columns.map(key => `"${String(row[key] ?? '').replaceAll('"', '""')}"`).join(','))].join('\r\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a'); link.href = url; link.download = 'voxguard-history.csv'; link.click(); URL.revokeObjectURL(url)
  }
  return <div>
    <PageHeading eyebrow="AUDIT TRAIL" title="Detection history" description="Review persistent analysis records. Uploaded audio is not stored in history." action={<button className="btn btn-outline btn-sm" onClick={exportRows} disabled={!filtered.length}><Download size={15} /> Export CSV</button>} />
    {error && <DemoNotice>{error}</DemoNotice>}
    <Panel title="Analysis records" subtitle={`${filtered.length} saved records`} className="history-panel">
      <div className="table-toolbar"><label className="history-search"><Search size={16} /><input value={query} onChange={event => setQuery(event.target.value)} placeholder="Search file or analysis type" /></label><label className="filter-select"><SlidersHorizontal size={15} /><select value={filter} onChange={event => setFilter(event.target.value)}><option value="ALL">All results</option><option value="REAL">REAL</option><option value="FAKE">FAKE</option><option value="UNCERTAIN">UNCERTAIN</option></select></label></div>
      {filtered.length ? <div className="table-wrap"><table className="data-table history-table"><thead><tr><th>FILE NAME</th><th>ANALYSED</th><th>TYPE</th><th>RESULT</th><th>CONFIDENCE</th><th>DURATION</th><th>SECURITY DECISION</th></tr></thead><tbody>{filtered.map((row, index) => <tr key={row.record_id || `${row.filename}-${index}`}><td><span className="file-cell"><span className="table-file-icon"><FileAudio2 size={16} /></span><b>{row.filename}</b></span></td><td>{row.time}</td><td>{row.analysis_type?.replaceAll('_', ' ')}</td><td><StatusBadge status={row.prediction} /></td><td>{typeof row.confidence === 'number' ? `${(row.confidence * 100).toFixed(1)}%` : '—'}</td><td>{typeof row.duration_sec === 'number' ? `${row.duration_sec.toFixed(1)} sec` : '—'}</td><td>{row.security_decision?.replaceAll('_', ' ') || '—'}</td></tr>)}</tbody></table></div> : <EmptyState icon={Search} title={error ? 'History is unavailable' : 'No saved analyses'} body={error ? 'Check that the API is running, then refresh this page.' : 'Completed detection and verification runs will be listed here.'} />}
    </Panel>
  </div>
}
