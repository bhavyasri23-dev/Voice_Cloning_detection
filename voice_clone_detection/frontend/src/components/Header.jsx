import { Bell, ChevronDown, Menu, Search, ShieldCheck } from 'lucide-react'
import { useLocation } from 'react-router-dom'

const titles = {
  '/': ['Welcome back', 'Your voice security workspace'],
  '/dashboard': ['Dashboard', 'Activity and system overview'],
  '/detect': ['AI voice detection', 'Inspect an audio recording'],
  '/security': ['Cybersecurity analysis', 'Review an impersonation risk'],
  '/history': ['Detection history', 'Review recent analysis activity'],
  '/performance': ['Model performance', 'Evaluation metrics and test results'],
  '/about': ['About the project', 'Research goals and system architecture'],
}

export default function Header({ onMenu }) {
  const { pathname } = useLocation()
  const meta = titles[pathname] || titles['/']
  return (
    <header className="topbar">
      <div className="topbar-left">
        <button className="menu-button mobile-only" onClick={onMenu} aria-label="Open navigation"><Menu size={20} /></button>
        <div className="breadcrumb"><span>Workspace</span><b>/</b><strong>{meta[0]}</strong></div>
      </div>
      <div className="topbar-right">
        <div className="api-indicator"><span className="api-indicator-dot" /><span>Backend disconnected</span></div>
        <button className="topbar-icon" aria-label="Search"><Search size={17} /></button>
        <button className="topbar-icon notification-button" aria-label="Notifications"><Bell size={17} /><i /></button>
        <div className="topbar-divider" />
        <button className="profile-button"><span className="avatar">VG</span><span className="profile-name">Researcher</span><ChevronDown size={14} /></button>
      </div>
    </header>
  )
}
