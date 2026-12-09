import { useState } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import Header from './Header'
import Sidebar from './Sidebar'

const titles = {
  '/': 'Your voice security workspace', '/dashboard': 'Activity and system overview',
  '/detect': 'Inspect an audio recording', '/security': 'Review an impersonation risk',
  '/history': 'Review recent analysis activity', '/performance': 'Evaluation metrics and test results',
  '/about': 'Research goals and system architecture',
}

export default function AppShell() {
  const [menuOpen, setMenuOpen] = useState(false)
  const { pathname } = useLocation()
  return (
    <div className="app-frame">
      <Sidebar open={menuOpen} onClose={() => setMenuOpen(false)} />
      <div className="app-main">
        <Header onMenu={() => setMenuOpen(true)} />
        <main className="page-content">
          <div className="sr-only">{titles[pathname] || 'VoxGuard'}</div>
          <Outlet />
          <footer className="page-footer">
            <span>VoxGuard <i>•</i> B.Tech final-year project</span>
            <span><span className="footer-dot" /> Demo interface · no live analysis</span>
          </footer>
        </main>
      </div>
    </div>
  )
}
