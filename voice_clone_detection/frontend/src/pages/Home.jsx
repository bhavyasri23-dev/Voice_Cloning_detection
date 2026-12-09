import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowDownRight, ArrowRight, AudioLines, Fingerprint, LockKeyhole,
  Mic2, Radar, ShieldAlert, ShieldCheck, Sparkles, Waves,
} from 'lucide-react'
import { PageHeading } from '../components/UI'
import { getApiHealth } from '../services/api'

const steps = [
  { n: '01', icon: AudioLines, title: 'Capture the signal', body: 'Submit a short audio clip or record speech. The interface prepares it for analysis.' },
  { n: '02', icon: Sparkles, title: 'Inspect voice cues', body: 'The current RF, calibrated SVM, and CNN ensemble scores audio for synthetic-speech cues.' },
  { n: '03', icon: ShieldCheck, title: 'Choose a safe response', body: 'Use the result as one signal in a verification workflow. Uncertain audio should be checked another way.' },
]

export default function Home() {
  const [apiReady, setApiReady] = useState(false)
  useEffect(() => { getApiHealth().then(data => setApiReady(data.status === 'ok')).catch(() => setApiReady(false)) }, [])
  return (
    <div className="home-page">
      <PageHeading eyebrow="VOICE AUTHENTICITY · CYBER DEFENSE" title="Your voice security workspace" description="A research prototype for identifying synthetic speech and responding to voice-based impersonation attempts." />
      <section className="hero-card">
        <div className="hero-grid" />
        <div className="hero-copy">
          <div className="hero-chip"><span className="chip-pulse" /> PROJECT PROTOTYPE <span className="chip-divider" /> {apiReady ? 'API CONNECTED' : 'API OFFLINE'}</div>
          <h2>Trust the voice.<br /><span>Verify the signal.</span></h2>
          <p>Voice cloning can make an attacker sound familiar. VoxGuard explores a safer workflow: detect suspicious audio, communicate uncertainty, and request verification before taking high-risk action.</p>
          <div className="hero-actions">
            <Link to="/detect" className="btn btn-primary">Start voice detection <ArrowRight size={16} /></Link>
            <Link to="/about" className="btn btn-ghost">Explore the project</Link>
          </div>
          <div className="hero-meta"><span><ShieldCheck size={15} /> Human-in-the-loop design</span><i /><span><LockKeyhole size={14} /> {apiReady ? 'Local API ready' : 'Start the local API to analyze audio'}</span></div>
        </div>
        <div className="hero-visual" aria-hidden="true">
          <div className="orbit orbit-one" /><div className="orbit orbit-two" />
          <div className="scan-ring"><div className="scan-core"><Waves size={36} /></div><i className="scan-dot dot-a" /><i className="scan-dot dot-b" /><i className="scan-dot dot-c" /></div>
          <div className="signal-card signal-top"><span className="signal-icon"><Fingerprint size={16} /></span><div><b>VOICE SIGNAL</b><small>Awaiting audio input</small></div><span className="signal-idle" /></div>
          <div className="signal-card signal-bottom"><span className="signal-icon shield-icon"><ShieldAlert size={16} /></span><div><b>RISK RESPONSE</b><small>Verification-first workflow</small></div><span className="signal-chevron"><ArrowDownRight size={15} /></span></div>
          <div className="visual-caption"><span className="visual-bars"><i /><i /><i /><i /><i /><i /><i /><i /><i /></span> SIGNAL ANALYSIS LAYER</div>
        </div>
        <div className="hero-watermark">VG</div>
      </section>

      <div className="home-section-heading"><div><p className="eyebrow">THE THREAT</p><h2>When a familiar voice isn’t enough</h2></div><span className="section-index">01 <i>/</i> 03</span></div>
      <section className="threat-grid">
        <article className="threat-card threat-main"><div className="threat-icon"><Mic2 size={20} /></div><p className="card-kicker">VOICE CLONING</p><h3>Speech can be synthesized to sound like someone you know.</h3><p>Generative systems can reproduce voice qualities from recorded samples. A convincing voice alone is not reliable proof of identity.</p><div className="sound-wave"><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /></div></article>
        <article className="threat-card"><span className="threat-number">01</span><div className="threat-icon threat-icon-warn"><ShieldAlert size={20} /></div><p className="card-kicker">IMPERSONATION ATTACK</p><h3>Urgency is used to bypass judgment.</h3><p>Attackers may ask for a transfer, credentials, or confidential information while discouraging callbacks.</p><Link to="/security" className="text-link">See the response layer <ArrowRight size={14} /></Link></article>
        <article className="threat-card"><span className="threat-number">02</span><div className="threat-icon threat-icon-blue"><Radar size={20} /></div><p className="card-kicker">DEFENSE PRINCIPLE</p><h3>Detection supports verification.</h3><p>Use a model score as one risk signal. A high-impact request should still be confirmed through a trusted channel.</p><Link to="/about" className="text-link">How the project works <ArrowRight size={14} /></Link></article>
      </section>

      <div className="home-section-heading process-heading"><div><p className="eyebrow">THE WORKFLOW</p><h2>From audio to informed action</h2></div><p className="process-note">Upload analysis · optional speaker comparison</p></div>
      <section className="steps-grid">
        {steps.map(({ n, icon: Icon, title, body }) => <article className="step-card" key={n}><div className="step-top"><span>{n}</span><Icon size={19} /></div><h3>{title}</h3><p>{body}</p></article>)}
      </section>

      <section className="home-cta"><div><p className="eyebrow">READY TO EXPLORE?</p><h2>Enroll a speaker or analyze audio</h2><p>Register consented voice samples, run the existing detector, and inspect saved results.</p></div><Link to="/register" className="btn btn-outline">Register speaker</Link><Link to="/detect" className="btn btn-primary">Open voice detection <ArrowRight size={16} /></Link></section>
    </div>
  )
}
