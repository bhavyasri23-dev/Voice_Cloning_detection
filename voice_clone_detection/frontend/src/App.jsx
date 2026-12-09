import { Navigate, Route, Routes } from 'react-router-dom'
import AppShell from './components/AppShell'
import About from './pages/About'
import Dashboard from './pages/Dashboard'
import Detection from './pages/Detection'
import History from './pages/History'
import Home from './pages/Home'
import Performance from './pages/Performance'
import Registration from './pages/Registration'
import Security from './pages/Security'
import Verification from './pages/Verification'

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Home />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/detect" element={<Detection />} />
        <Route path="/register" element={<Registration />} />
        <Route path="/verify" element={<Verification />} />
        <Route path="/security" element={<Security />} />
        <Route path="/history" element={<History />} />
        <Route path="/performance" element={<Performance />} />
        <Route path="/about" element={<About />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
