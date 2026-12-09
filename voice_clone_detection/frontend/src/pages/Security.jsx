import { useState } from 'react'
import { AlertOctagon, ArrowRight, Check, CircleHelp, ClipboardCheck, Headphones, LockKeyhole, PhoneCall, ShieldCheck, UserRoundCheck } from 'lucide-react'
import { DemoNotice, PageHeading, Panel, StatusBadge } from '../components/UI'

const actions = [
  { key: 'allow', label: 'Allow', icon: ShieldCheck, text: 'Allow this request to continue' },
  { key: 'verify', label: 'Request verification', icon: PhoneCall, text: 'Verify through a trusted channel' },
  { key: 'hold', label: 'Hold / block', icon: LockKeyhole, text: 'Pause the request for review' },
]

export default function Security() {
  const [selected, setSelected] = useState('verify')
  const [applied, setApplied] = useState('')
  return <div>
    <PageHeading eyebrow="RESPONSE WORKFLOW" title="Cybersecurity analysis" description="Explore how a voice authenticity signal could inform a cautious response." />
    <DemoNotice>Simulation only. No calls, transactions, accounts, or access controls are affected by these controls.</DemoNotice>
    <div className="security-layout">
      <Panel title="Risk assessment" subtitle="Illustrative scenario · not a live model result" className="risk-panel">
        <div className="risk-summary"><div className="risk-gauge"><div className="risk-gauge-inner"><AlertOctagon size={22} /><b>—</b><small>NO SCORE</small></div></div><div className="risk-copy"><span className="risk-label">CURRENT RISK LEVEL</span><h2>Awaiting analysis</h2><p>A security assessment requires a response from the detection API. No risk level is being calculated in this demo.</p><span className="assessment-state"><i /> Model response unavailable</span></div></div>
        <div className="risk-reasons"><h3><CircleHelp size={16} /> What can affect the assessment?</h3><div className="reason-grid"><div><Headphones size={16} /><span>Model score and uncertainty</span></div><div><UserRoundCheck size={16} /><span>Request context and identity checks</span></div><div><ClipboardCheck size={16} /><span>Independent confirmation status</span></div></div></div>
      </Panel>

      <Panel title="Response simulator" subtitle="Choose a simulated action for this prototype">
        <div className="scenario-callout"><span><PhoneCall size={16} /></span><div><b>High-impact voice request</b><small>Example scenario · no real caller or transaction</small></div><StatusBadge status="UNCERTAIN">DEMO</StatusBadge></div>
        <p className="scenario-question">A caller asks for an urgent account change and discourages callback verification. How should a response workflow proceed?</p>
        <div className="response-options">{actions.map(({ key, label, icon: Icon, text }) => <button key={key} className={`response-option ${selected === key ? 'response-option-active' : ''}`} onClick={() => { setSelected(key); setApplied('') }}><span className="response-radio">{selected === key && <i />}</span><span className="response-option-icon"><Icon size={17} /></span><span className="response-option-copy"><b>{label}</b><small>{text}</small></span></button>)}</div>
        <button className="btn btn-primary response-submit" onClick={() => setApplied(selected)}>Simulate selected action <ArrowRight size={16} /></button>
        {applied && <div className="simulation-result"><Check size={17} /><span><b>{actions.find(action => action.key === applied)?.label} selected.</b> This is a local UI simulation only; no security action was executed.</span></div>}
      </Panel>

      <Panel title="Verification playbook" subtitle="Recommended human checks for high-impact requests" className="playbook-panel">
        <div className="playbook-steps"><div><span>1</span><div><b>Pause the request</b><p>Do not act solely on an urgent voice instruction.</p></div></div><div><span>2</span><div><b>Use a known contact method</b><p>Call back using a trusted number already on file.</p></div></div><div><span>3</span><div><b>Confirm through a second factor</b><p>Follow your organization’s established verification policy.</p></div></div></div>
        <div className="playbook-footer"><ShieldCheck size={16} /> Voice analysis should support established security controls, not replace them.</div>
      </Panel>
    </div>
  </div>
}
