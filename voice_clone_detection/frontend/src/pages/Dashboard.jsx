import { useEffect, useState } from 'react'
import { Activity, AudioLines, CircleAlert, FileAudio2, ShieldCheck, Sparkles } from 'lucide-react'
import { Link } from 'react-router-dom'
import { DemoNotice, MetricCard, PageHeading, Panel, StatusBadge } from '../components/UI'
import { getApiHealth, getHistory } from '../services/api'

export default function Dashboard() {
  const [records, setRecords] = useState([])
  const [health, setHealth] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    Promise.all([getHistory({ limit: 500 }), getApiHealth()]).then(([history, status]) => { setRecords(history.records || []); setHealth(status) })
      .catch(cause => setError(cause?.response?.data?.detail || cause.message || 'The API is unavailable.'))
  }, [])
  const real = records.filter(item => item.prediction === 'REAL').length
  const fake = records.filter(item => item.prediction === 'FAKE').length
  const uncertain = records.filter(item => item.prediction === 'UNCERTAIN').length
  const recent = [...records].reverse().slice(-5).reverse()
  return <div>
    <PageHeading eyebrow="SYSTEM OVERVIEW" title="Dashboard" description="Live analysis counts and recent outcomes from the VoxGuard database." action={<Link to="/detect" className="btn btn-primary btn-sm"><AudioLines size={16} /> New analysis</Link>} />
    {error && <DemoNotice>{error}</DemoNotice>}
    <section className="metric-grid dashboard-metrics">
      <MetricCard icon={FileAudio2} label="Audio files analysed" value={String(records.length)} detail="Persistent history" tone="blue" />
      <MetricCard icon={ShieldCheck} label="REAL verdicts" value={String(real)} detail="Detector outputs" tone="mint" />
      <MetricCard icon={Sparkles} label="FAKE verdicts" value={String(fake)} detail="Detector outputs" tone="purple" />
      <MetricCard icon={CircleAlert} label="Uncertain" value={String(uncertain)} detail="Unresolved spoof results" tone="amber" />
    </section>
    <div className="dashboard-layout">
      <Panel title="API and model status" subtitle="Current backend health" className="system-panel">
        <div className="system-state"><span className="system-state-icon"><Activity size={19} /></span><div><b>{health?.status === 'ok' ? 'VoxGuard API ready' : 'API unavailable'}</b><small>{health ? `${health.analysis_window_sec}s analysis window · ${health.max_upload_mb} MB max upload` : 'Start FastAPI to load model status'}</small></div><span className={`status-badge ${health?.status === 'ok' ? 'status-real' : 'status-uncertain'}`}>{health?.status === 'ok' ? 'ONLINE' : 'OFFLINE'}</span></div>
        <div className="system-stat"><span><ShieldCheck size={15} /> Speaker registration</span><b>{health?.biometric_encryption_ready ? 'Encryption ready' : 'Unavailable'}</b></div>
        <div className="system-stat"><span><Sparkles size={15} /> Spoof detector</span><b>{health?.status === 'ok' ? 'RF + SVM + CNN' : 'Offline'}</b></div>
      </Panel>
      <Panel title="Recent detection activity" subtitle="Saved detector and combined-analysis records" className="recent-panel">
        {recent.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>FILE</th><th>TIME</th><th>TYPE</th><th>RESULT</th><th>CONFIDENCE</th></tr></thead><tbody>{recent.map((item, index) => <tr key={item.record_id || `${item.filename}-${index}`}><td><span className="file-cell"><span className="table-file-icon"><FileAudio2 size={16} /></span><b>{item.filename}</b></span></td><td>{item.time}</td><td>{item.analysis_type?.replaceAll('_', ' ')}</td><td><StatusBadge status={item.prediction} /></td><td>{typeof item.confidence === 'number' ? `${(item.confidence * 100).toFixed(1)}%` : '—'}</td></tr>)}</tbody></table></div> : <p>No saved analysis records yet. Run an audio analysis to populate the dashboard.</p>}
      </Panel>
    </div>
    <div className="chart-footnote"><Activity size={14} /> Metrics are computed from saved project history; they are not illustrative sample data.</div>
  </div>
}
