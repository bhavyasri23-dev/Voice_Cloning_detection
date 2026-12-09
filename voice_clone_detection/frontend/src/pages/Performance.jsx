import { Activity, BarChart3, CircleHelp, Crosshair, Gauge, Target } from 'lucide-react'
import { DemoNotice, EmptyState, PageHeading, Panel } from '../components/UI'

const metrics = [
  { icon: Gauge, label: 'Accuracy', key: 'accuracy' },
  { icon: Crosshair, label: 'Precision', key: 'precision' },
  { icon: Target, label: 'Recall', key: 'recall' },
  { icon: Activity, label: 'F1-score', key: 'f1' },
]

export default function Performance() {
  return <div>
    <PageHeading eyebrow="MODEL EVALUATION" title="Model performance" description="Review validated metrics when the evaluation endpoint is connected." />
    <div className="integration-callout"><span><CircleHelp size={18} /></span><div><b>Actual model metrics are not connected</b><p>No accuracy, precision, recall, F1-score, or confusion matrix is shown because the frontend has not received verified evaluation data from the backend.</p></div></div>
    <section className="performance-metrics">{metrics.map(({ icon: Icon, label }) => <article className="performance-metric" key={label}><span><Icon size={17} /></span><small>{label.toUpperCase()}</small><b>—</b><i>Awaiting API data</i></article>)}</section>
    <div className="performance-layout">
      <Panel title="Confusion matrix" subtitle="Counts from a labelled evaluation set" className="confusion-panel">
        <div className="matrix-wrap"><div className="matrix-axis-title">PREDICTED LABEL</div><div className="matrix-top-labels"><span>REAL</span><span>FAKE</span></div><div className="matrix-body"><div className="matrix-side-label">ACTUAL LABEL</div><div className="matrix-row-labels"><span>REAL</span><span>FAKE</span></div><div className="matrix-cells"><div>—</div><div>—</div><div>—</div><div>—</div></div></div><div className="matrix-legend"><span><i className="matrix-good" />Correct classification</span><span><i className="matrix-error" />Classification error</span></div></div>
        <div className="matrix-empty">Matrix values will appear after a verified test report is provided by the backend.</div>
      </Panel>
      <Panel title="Evaluation context" subtitle="What a useful report should include">
        <div className="evaluation-checklist"><div><i>01</i><span><b>Held-out data</b><small>Recordings not used for fitting or model selection</small></span></div><div><i>02</i><span><b>Class-wise results</b><small>Genuine and synthetic metrics shown separately</small></span></div><div><i>03</i><span><b>Recording diversity</b><small>Devices, rooms, codecs, speakers, and generators</small></span></div><div><i>04</i><span><b>Uncertainty and coverage</b><small>Abstentions reported alongside resolved predictions</small></span></div></div>
        <div className="evaluation-note"><BarChart3 size={15} /> Demo values are intentionally omitted.</div>
      </Panel>
    </div>
    <Panel title="Evaluation source" subtitle="Connection status" className="performance-source"><EmptyState icon={BarChart3} title="No evaluation report connected" body="Configure GET /api/model/metrics after the backend exposes validated metrics. This page will then render the returned values." /></Panel>
  </div>
}
