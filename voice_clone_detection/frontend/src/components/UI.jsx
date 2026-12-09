import { ArrowUpRight, Info } from 'lucide-react'

export function PageHeading({ eyebrow, title, description, action }) {
  return (
    <div className="page-heading">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h1>{title}</h1>
        {description && <p className="page-description">{description}</p>}
      </div>
      {action && <div className="page-heading-action">{action}</div>}
    </div>
  )
}

export function Panel({ title, subtitle, action, children, className = '' }) {
  return (
    <section className={`panel ${className}`}>
      {(title || subtitle || action) && (
        <div className="panel-heading">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p>{subtitle}</p>}
          </div>
          {action}
        </div>
      )}
      {children}
    </section>
  )
}

const statusStyles = {
  REAL: 'status-real',
  FAKE: 'status-fake',
  UNCERTAIN: 'status-uncertain',
  REVIEW: 'status-uncertain',
  ALLOW: 'status-real',
  VERIFIED: 'status-real',
  BLOCK: 'status-fake',
  HOLD: 'status-uncertain',
}

export function StatusBadge({ status, children }) {
  return <span className={`status-badge ${statusStyles[status] || 'status-neutral'}`}>{children || status}</span>
}

export function DemoNotice({ children = 'Demo data only — backend is not connected.' }) {
  return <div className="demo-notice"><Info size={15} /><span>{children}</span></div>
}

export function EmptyState({ icon: Icon = Info, title, body, action }) {
  return (
    <div className="empty-state">
      <div className="empty-icon"><Icon size={20} /></div>
      <h3>{title}</h3>
      <p>{body}</p>
      {action}
    </div>
  )
}

export function MetricCard({ icon: Icon, label, value, detail, tone = 'blue', trend }) {
  return (
    <article className="metric-card">
      <div className="metric-topline">
        <span className={`metric-icon tone-${tone}`}><Icon size={18} /></span>
        {trend && <span className="metric-trend"><ArrowUpRight size={13} />{trend}</span>}
      </div>
      <p className="metric-label">{label}</p>
      <div className="metric-value">{value}</div>
      <p className="metric-detail">{detail}</p>
    </article>
  )
}

export function SectionLabel({ children }) {
  return <p className="section-label">{children}</p>
}
