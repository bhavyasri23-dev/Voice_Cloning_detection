import { useEffect, useState } from 'react'
import { AlertCircle, AudioLines, Fingerprint, ShieldAlert, ShieldCheck, ShieldQuestion } from 'lucide-react'
import { DemoNotice, EmptyState, PageHeading, Panel, StatusBadge } from '../components/UI'
import { getProfiles, verifyVoice } from '../services/api'

export default function Verification() {
  const [profiles, setProfiles] = useState([])
  const [profileId, setProfileId] = useState('')
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    getProfiles().then(data => { const rows = data.profiles || []; setProfiles(rows); setProfileId(rows[0]?.profile_id || '') })
      .catch(cause => setError(cause?.response?.data?.detail || cause.message || 'Could not load speaker profiles.'))
  }, [])

  async function submit(event) {
    event.preventDefault()
    if (!file || !profileId) return
    setLoading(true); setError(''); setResult(null)
    try { setResult(await verifyVoice(profileId, file)) }
    catch (cause) { setError(cause?.response?.data?.detail || cause.message || 'Voice analysis failed.') }
    finally { setLoading(false) }
  }

  return <div>
    <PageHeading eyebrow="IDENTITY & SPOOF ANALYSIS" title="Voice identity verification" description="Compare an incoming clip with an enrolled speaker and run synthetic-speech detection as a separate analysis." />
    <DemoNotice>Speaker similarity is shown as evidence, not a match decision: this project has no validated identity threshold. A REAL spoof verdict also does not prove who is speaking.</DemoNotice>
    {error && <div className="inline-error"><AlertCircle size={17} /><span>{error}</span></div>}
    <div className="detection-layout">
      <Panel title="Incoming voice" subtitle="Use a clear WAV, FLAC, or OGG recording with at least two seconds of speech">
        {!profiles.length ? <EmptyState icon={Fingerprint} title="No registered speaker profiles" body="Register at least two consented samples before running identity comparison." /> : <form onSubmit={submit}>
          <label className="form-field">Registered speaker<select value={profileId} onChange={event => setProfileId(event.target.value)}>{profiles.map(profile => <option value={profile.profile_id} key={profile.profile_id}>{profile.display_name} · {profile.sample_count} samples</option>)}</select></label>
          <label className="dropzone"><AudioLines size={20} /><h3>Select incoming audio</h3><p>WAV, FLAC, or OGG · up to 20 MB</p><input type="file" accept=".wav,.flac,.ogg" onChange={event => setFile(event.target.files?.[0] || null)} /></label>
          {file && <div className="selected-file"><AudioLines size={16} /><span>{file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB</span></div>}
          <button className="btn btn-primary" type="submit" disabled={!file || !profileId || loading}>{loading ? 'Running both analyses…' : 'Verify voice and detect spoof'}</button>
        </form>}
      </Panel>
      <Panel title="Verification result" subtitle="Identity comparison and spoof detection remain independent">
        {!result ? <EmptyState icon={ShieldQuestion} title="No verification run yet" body="Select an enrolled speaker and an incoming audio clip to see both model results." /> : <div>
          <div className="result-detail-grid"><div><small>SPEAKER OUTCOME</small><b>{result.identity?.identity_outcome || 'UNCERTAIN'}</b></div><div><small>COSINE SIMILARITY</small><b>{typeof result.identity?.similarity_score === 'number' ? result.identity.similarity_score.toFixed(4) : 'Unavailable'}</b></div></div>
          <p>{result.identity?.decision_reason || 'Similarity score is not a probability.'}</p>
          <div className="result-detail-grid"><div><small>SYNTHETIC SPEECH VERDICT</small><StatusBadge status={result.spoof?.verdict}>{result.spoof?.verdict || 'UNCERTAIN'}</StatusBadge></div><div><small>DETECTOR CONFIDENCE</small><b>{typeof result.spoof?.confidence === 'number' ? `${(result.spoof.confidence * 100).toFixed(1)}%` : 'Unavailable'}</b></div></div>
          <div className="result-detail-grid"><div><small>COMBINED DECISION</small><b>{(result.combined?.security_decision || 'INSUFFICIENT_EVIDENCE').replaceAll('_', ' ')}</b></div><div><small>SECURITY GUIDANCE</small><b>{result.security?.action || 'Verify independently'}</b></div></div>
          {result.spoof?.scores && <div className="score-list"><p>Detector component scores · P(FAKE)</p>{Object.entries(result.spoof.scores).map(([name, score]) => <div key={name}><span>{name.replaceAll('_', ' ')}</span><b>{(score * 100).toFixed(1)}%</b></div>)}</div>}
          <p className="result-disclaimer"><ShieldAlert size={14} /> {result.combined?.summary}</p>
        </div>}
      </Panel>
    </div>
  </div>
}
