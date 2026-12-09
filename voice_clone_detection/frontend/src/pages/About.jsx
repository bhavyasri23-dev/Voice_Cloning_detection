import { ArrowRight, AudioLines, Cpu, Fingerprint, GitBranch, LockKeyhole, RadioTower, ShieldCheck, Sparkles, Workflow } from 'lucide-react'
import { Link } from 'react-router-dom'
import { PageHeading, Panel } from '../components/UI'

const objectives = [
  { icon: AudioLines, title: 'Identify synthetic speech', body: 'Explore whether audio signals contain cues that help distinguish human speech from cloned or generated voices.' },
  { icon: ShieldCheck, title: 'Support safer decisions', body: 'Translate a model response into a cautious security workflow that can request verification or pause an action.' },
  { icon: Fingerprint, title: 'Communicate uncertainty', body: 'Avoid presenting every model output as certain. Unfamiliar audio should trigger additional checks.' },
]

export default function About() {
  return <div>
    <PageHeading eyebrow="PROJECT OVERVIEW" title="About VoxGuard" description="AI-powered real-time detection and prevention of voice cloning impersonation attacks." />
    <section className="about-intro"><div className="about-emblem"><div><AudioLines size={30} /></div><i /><i /><i /></div><div><span className="about-kicker">B.TECH FINAL-YEAR PROJECT</span><h2>Voice authenticity as one layer of defense.</h2><p>This project explores how synthetic voice detection could support safer identity verification. It combines an audio analysis layer with a response workflow designed to slow down high-risk impersonation attempts.</p><div className="about-tags"><span><Cpu size={13} /> Machine learning</span><span><LockKeyhole size={13} /> Cybersecurity</span><span><Workflow size={13} /> Human verification</span></div></div></section>

    <div className="home-section-heading about-section-heading"><div><p className="eyebrow">PROJECT OBJECTIVES</p><h2>What the prototype is designed to explore</h2></div></div>
    <section className="objective-grid">{objectives.map(({ icon: Icon, title, body }, index) => <article className="objective-card" key={title}><div className="objective-top"><span>0{index + 1}</span><Icon size={19} /></div><h3>{title}</h3><p>{body}</p></article>)}</section>

    <div className="about-columns">
      <Panel title="Detection layer" subtitle="Audio analysis" className="architecture-panel"><div className="architecture-icon"><AudioLines size={20} /></div><p>The detection layer accepts audio, prepares an analysis request, and can return a REAL, FAKE, or UNCERTAIN assessment when a validated model endpoint is connected.</p><div className="architecture-flow"><span>Audio input</span><i /><span>Model analysis</span><i /><span>Result + uncertainty</span></div></Panel>
      <Panel title="Prevention layer" subtitle="Security response" className="architecture-panel"><div className="architecture-icon architecture-icon-mint"><ShieldCheck size={20} /></div><p>The prevention layer presents risk context and verification options. In this frontend, actions are simulations and do not enforce access controls or block transactions.</p><div className="architecture-flow"><span>Risk signal</span><i /><span>Human review</span><i /><span>Verify / hold</span></div></Panel>
    </div>

    <Panel title="Technology stack" subtitle="Frontend framework and future API boundary" className="stack-panel"><div className="stack-grid"><div><span className="stack-logo stack-react">⚛</span><b>React</b><small>Interface components</small></div><div><span className="stack-logo stack-vite">ϟ</span><b>Vite</b><small>Development + build</small></div><div><span className="stack-logo stack-tailwind">≈</span><b>Tailwind CSS</b><small>Utility-first styling</small></div><div><span className="stack-logo stack-router">↗</span><b>React Router</b><small>Client navigation</small></div><div><span className="stack-logo stack-chart">▥</span><b>Recharts</b><small>Dashboard charts</small></div><div><span className="stack-logo stack-axios">⇄</span><b>Axios</b><small>Prepared API client</small></div></div><div className="stack-api"><RadioTower size={16} /><span>API client prepared · backend endpoints not connected</span><GitBranch size={15} /></div></Panel>

    <section className="about-bottom-cta"><div><p className="eyebrow">EXPLORE THE INTERFACE</p><h2>Try the analysis workspace</h2><p>Upload audio, preview playback, or test the local recording controls.</p></div><Link to="/detect" className="btn btn-primary">Open detection <ArrowRight size={16} /></Link><Sparkles className="about-sparkle" size={26} /></section>
  </div>
}
