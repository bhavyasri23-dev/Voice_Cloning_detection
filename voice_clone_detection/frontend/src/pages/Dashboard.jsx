import { Activity, AudioLines, CircleAlert, FileAudio2, ShieldCheck, Sparkles, Timer } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Link } from 'react-router-dom'
import { DemoNotice, MetricCard, PageHeading, Panel, StatusBadge } from '../components/UI'

const weekly = [
  { day: 'Mon', analyzed: 12, genuine: 8 }, { day: 'Tue', analyzed: 18, genuine: 11 },
  { day: 'Wed', analyzed: 15, genuine: 9 }, { day: 'Thu', analyzed: 23, genuine: 14 },
  { day: 'Fri', analyzed: 19, genuine: 12 }, { day: 'Sat', analyzed: 27, genuine: 16 },
  { day: 'Sun', analyzed: 21, genuine: 13 },
]

const activity = [
  { file: 'team-briefing.wav', time: 'Today, 10:42 AM', type: 'Meeting audio', status: 'REAL', score: '94%' },
  { file: 'voice-message-08.mp3', time: 'Today, 9:18 AM', type: 'Voice message', status: 'UNCERTAIN', score: '—' },
  { file: 'support-call.wav', time: 'Yesterday, 4:06 PM', type: 'Call recording', status: 'FAKE', score: '91%' },
  { file: 'project-update.wav', time: 'Yesterday, 11:31 AM', type: 'Voice message', status: 'REAL', score: '97%' },
]

export default function Dashboard() {
  return <div>
    <PageHeading eyebrow="SYSTEM OVERVIEW" title="Dashboard" description="A snapshot of voice analysis activity and recent outcomes." action={<Link to="/detect" className="btn btn-primary btn-sm"><AudioLines size={16} /> New analysis</Link>} />
    <DemoNotice>Demo statistics for layout preview only. They are not results from your detection model.</DemoNotice>
    <section className="metric-grid dashboard-metrics">
      <MetricCard icon={FileAudio2} label="Audio files analysed" value="128" detail="Demo total · all time" tone="blue" trend="12%" />
      <MetricCard icon={ShieldCheck} label="Genuine voice" value="76" detail="Demo detections" tone="mint" />
      <MetricCard icon={Sparkles} label="Synthetic voice" value="39" detail="Demo detections" tone="purple" />
      <MetricCard icon={CircleAlert} label="Uncertain" value="13" detail="Demo abstentions" tone="amber" />
    </section>

    <div className="dashboard-layout">
      <Panel title="Analysis activity" subtitle="Demo sample · last seven days" className="chart-panel">
        <div className="chart-legend"><span><i className="legend-blue" />Analysed</span><span><i className="legend-mint" />Genuine</span><small>DEMO</small></div>
        <div className="activity-chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={weekly} margin={{ top: 10, right: 8, left: -18, bottom: 0 }}>
          <defs><linearGradient id="blueFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#4ea7ff" stopOpacity={0.22} /><stop offset="95%" stopColor="#4ea7ff" stopOpacity={0} /></linearGradient><linearGradient id="mintFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#55dbb1" stopOpacity={0.14} /><stop offset="95%" stopColor="#55dbb1" stopOpacity={0} /></linearGradient></defs>
          <CartesianGrid stroke="#21314a" strokeDasharray="3 5" vertical={false} /><XAxis dataKey="day" axisLine={false} tickLine={false} tick={{ fill: '#8291aa', fontSize: 11 }} dy={9} /><YAxis axisLine={false} tickLine={false} tick={{ fill: '#8291aa', fontSize: 11 }} /><Tooltip contentStyle={{ background: '#111b2d', border: '1px solid #283953', borderRadius: 12, color: '#e6eefb' }} />
          <Area type="monotone" dataKey="analyzed" stroke="#4ea7ff" strokeWidth={2.3} fill="url(#blueFill)" /><Area type="monotone" dataKey="genuine" stroke="#55dbb1" strokeWidth={2} fill="url(#mintFill)" />
        </AreaChart></ResponsiveContainer></div>
        <div className="chart-footnote"><Activity size={14} /> Values are illustrative and are not connected to backend records.</div>
      </Panel>

      <Panel title="Model status" subtitle="Connection and evaluation readiness" className="system-panel">
        <div className="system-state"><span className="system-state-icon"><CircleAlert size={19} /></span><div><b>Awaiting backend connection</b><small>No live model response available</small></div><span className="status-badge status-uncertain">OFFLINE</span></div>
        <div className="system-stat"><span><Timer size={15} /> Average processing time</span><b>—</b></div>
        <div className="system-stat"><span><Sparkles size={15} /> Active model version</span><b>Not connected</b></div>
        <div className="system-stat"><span><ShieldCheck size={15} /> Last model evaluation</span><b>Unavailable</b></div>
        <div className="system-note">Live health, latency, and model metrics will appear after API integration.</div>
      </Panel>
    </div>

    <Panel title="Recent detection activity" subtitle="Demo records · illustrative only" action={<Link to="/history" className="text-link">View all <span>→</span></Link>} className="recent-panel">
      <div className="table-wrap"><table className="data-table"><thead><tr><th>FILE</th><th>TYPE</th><th>DATE & TIME</th><th>RESULT</th><th>CONFIDENCE</th></tr></thead><tbody>{activity.map(item => <tr key={item.file}><td><span className="file-cell"><span className="table-file-icon"><FileAudio2 size={16} /></span><b>{item.file}</b></span></td><td>{item.type}</td><td>{item.time}</td><td><StatusBadge status={item.status} /></td><td>{item.score}</td></tr>)}</tbody></table></div>
    </Panel>
  </div>
}
