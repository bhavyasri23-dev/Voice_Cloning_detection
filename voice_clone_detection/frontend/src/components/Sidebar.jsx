import { useEffect, useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  Activity, AudioLines, ChevronLeft, CircleHelp, Fingerprint, Gauge, History,
  Home, Info, LayoutDashboard, Shield, ShieldCheck, UserRoundPlus, Waves, X,
} from 'lucide-react'
import { getApiHealth } from '../services/api'

const nav = [
  { label: 'Overview', items: [
    { to: '/', label: 'Home', icon: Home, end: true },
    { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  ] },
  { label: 'Detection', items: [
    { to: '/detect', label: 'AI voice detection', icon: AudioLines, pill: 'LIVE' },
    { to: '/register', label: 'Register speaker', icon: UserRoundPlus },
    { to: '/verify', label: 'Verify speaker', icon: Fingerprint },
    { to: '/security', label: 'Security analysis', icon: Shield },
    { to: '/history', label: 'Detection history', icon: History },
  ] },
  { label: 'System', items: [
    { to: '/performance', label: 'Model performance', icon: Activity },
    { to: '/about', label: 'About project', icon: CircleHelp },
  ] },
]

export default function Sidebar({ open, onClose }) {
  const location = useLocation()
  const [collapsed, setCollapsed] = useState(false)
  const [apiReady, setApiReady] = useState(false)
  useEffect(() => { getApiHealth().then(data => setApiReady(data.status === 'ok')).catch(() => setApiReady(false)) }, [])
  const active = nav.flatMap(group => group.items).find(item =>
    item.end ? location.pathname === item.to : location.pathname.startsWith(item.to) && item.to !== '/')

  return (
    <>
      {open && <button aria-label="Close navigation" className="mobile-scrim" onClick={onClose} />}
      <aside className={`sidebar ${collapsed ? 'sidebar-collapsed' : ''} ${open ? 'sidebar-open' : ''}`}>
        <div className="brand-row">
          <NavLink to="/" className="brand-mark" aria-label="VoxGuard home"><Waves size={21} /></NavLink>
          {!collapsed && <NavLink to="/" className="brand-copy"><strong>vox<span>guard</span></strong><small>VOICE SECURITY</small></NavLink>}
          <button className="sidebar-close mobile-only" onClick={onClose} aria-label="Close menu"><X size={19} /></button>
          <button className="collapse-button desktop-only" onClick={() => setCollapsed(!collapsed)} aria-label="Toggle sidebar">
            <ChevronLeft size={16} className={collapsed ? 'rotate-180' : ''} />
          </button>
        </div>

        <div className="workspace-switch">
          <span className="workspace-icon"><ShieldCheck size={16} /></span>
          {!collapsed && <span><b>Research workspace</b><small>Final-year project</small></span>}
          {!collapsed && <span className="workspace-dot" />}
        </div>

        <nav className="side-nav" aria-label="Main navigation">
          {nav.map(group => (
            <div className="nav-group" key={group.label}>
              {!collapsed && <p className="nav-group-label">{group.label}</p>}
              {group.items.map(item => {
                const Icon = item.icon
                return (
                  <NavLink key={item.to} to={item.to} end={item.end} onClick={onClose}
                    className={({ isActive }) => `nav-link ${isActive ? 'nav-link-active' : ''}`} title={collapsed ? item.label : undefined}>
                    <Icon size={18} strokeWidth={1.8} />
                    {!collapsed && <span>{item.label}</span>}
                    {!collapsed && item.pill && <small className="nav-live">{item.pill}</small>}
                    {active?.to === item.to && collapsed && <i className="active-rail" />}
                  </NavLink>
                )
              })}
            </div>
          ))}
        </nav>

        {!collapsed && <div className="sidebar-bottom">
          <div className="sidebar-status"><span className="status-pulse" /><span><b>{apiReady ? 'API connected' : 'API disconnected'}</b><small>{apiReady ? 'VoxGuard backend ready' : 'Start FastAPI on port 8000'}</small></span><Info size={14} /></div>
          <div className="sidebar-footer"><span className="avatar avatar-small">VG</span><div><b>Project workspace</b><small>Local prototype</small></div><Gauge size={16} /></div>
        </div>}
      </aside>
    </>
  )
}
