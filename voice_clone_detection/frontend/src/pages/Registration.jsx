import { useEffect, useState } from 'react'
import { AlertCircle, Fingerprint, RefreshCw, ShieldCheck, Trash2, Upload } from 'lucide-react'
import { DemoNotice, PageHeading, Panel } from '../components/UI'
import { deleteProfile, getProfiles, registerProfile } from '../services/api'

const RECOVERY = `$env:VOXGUARD_EMBEDDING_KEY = [Environment]::GetEnvironmentVariable('VOXGUARD_EMBEDDING_KEY', 'User')
& "$env:LOCALAPPDATA\\VoxGuard\\speaker-check-x64\\Scripts\\python.exe" -m streamlit run streamlit_app.py`

export default function Registration() {
  const [displayName, setDisplayName] = useState('')
  const [files, setFiles] = useState([])
  const [consent, setConsent] = useState(false)
  const [profiles, setProfiles] = useState([])
  const [status, setStatus] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  async function refresh() {
    try { const data = await getProfiles(); setStatus(data); setProfiles(data.profiles || []); setError('') }
    catch (cause) { setError(cause?.response?.data?.detail || cause.message || 'Could not reach the VoxGuard API.') }
  }
  useEffect(() => { refresh() }, [])

  async function submit(event) {
    event.preventDefault(); const form = event.currentTarget; setBusy(true); setError(''); setNotice('')
    try {
      const profile = await registerProfile(displayName, files)
      setNotice(`Profile “${profile.display_name}” saved with ${profile.sample_count} encrypted voice samples.`)
      setDisplayName(''); setFiles([]); setConsent(false)
      form.reset()
      await refresh()
    } catch (cause) { setError(cause?.response?.data?.detail || cause.message || 'Registration failed.') }
    finally { setBusy(false) }
  }

  async function remove(profile) {
    if (!window.confirm(`Delete ${profile.display_name} and its encrypted voice embeddings?`)) return
    setBusy(true); setError('')
    try { await deleteProfile(profile.profile_id); setNotice(`Deleted profile ${profile.display_name}.`); await refresh() }
    catch (cause) { setError(cause?.response?.data?.detail || cause.message || 'Could not delete the profile.') }
    finally { setBusy(false) }
  }

  const canRegister = status?.registration_enabled && displayName.trim() && consent && files.length >= 2 && !busy
  return <div>
    <PageHeading eyebrow="SPEAKER ENROLLMENT" title="Original voice registration" description="Enroll at least two consented recordings. Only encrypted speaker embeddings are retained; uploaded audio is processed temporarily." action={<button className="btn btn-outline btn-sm" onClick={refresh} disabled={busy}><RefreshCw size={15} /> Refresh profiles</button>} />
    {notice && <div className="simulation-result"><ShieldCheck size={17} /><span>{notice}</span></div>}
    {error && <div className="inline-error"><AlertCircle size={17} /><span>{error}</span></div>}
    {status && !status.registration_enabled && <Panel title="Registration is disabled" subtitle={status.registration_issue || 'Encryption is unavailable in the API process.'}>
      <p>The project key exists in your Windows user environment. Stop the old Streamlit process, then start the app from a new PowerShell window so it inherits the key and uses the isolated Python 3.12 runtime:</p>
      <pre className="code-block"><code>{RECOVERY}</code></pre>
      <p>For this React site, the FastAPI process must also use that same runtime and key. Start it in the same PowerShell window with:</p>
      <pre className="code-block"><code>{`$env:VOXGUARD_EMBEDDING_KEY = [Environment]::GetEnvironmentVariable('VOXGUARD_EMBEDDING_KEY', 'User')
& "$env:LOCALAPPDATA\\VoxGuard\\speaker-check-x64\\Scripts\\python.exe" -m pip install -r streamlit_requirements.txt
& "$env:LOCALAPPDATA\\VoxGuard\\speaker-check-x64\\Scripts\\python.exe" -m uvicorn api:app --reload`}</code></pre>
      <small>Keep the key private. Do not generate a replacement key for the existing biometric database.</small>
    </Panel>}
    {!status && <Panel title="Registration is disabled: API is not connected" subtitle="Start the backend in a new PowerShell process to load encryption and profile status.">
      <p>This project uses the existing user-level encryption key and isolated Python 3.12 runtime. Stop the old Streamlit process before starting it:</p>
      <pre className="code-block"><code>{RECOVERY}</code></pre>
      <p>To use this React website, run the API with the same runtime and key:</p>
      <pre className="code-block"><code>{`$env:VOXGUARD_EMBEDDING_KEY = [Environment]::GetEnvironmentVariable('VOXGUARD_EMBEDDING_KEY', 'User')
& "$env:LOCALAPPDATA\\VoxGuard\\speaker-check-x64\\Scripts\\python.exe" -m pip install -r streamlit_requirements.txt
& "$env:LOCALAPPDATA\\VoxGuard\\speaker-check-x64\\Scripts\\python.exe" -m uvicorn api:app --reload --host 127.0.0.1 --port 8000`}</code></pre>
    </Panel>}
    <div className="detection-layout">
      <Panel title="Create an encrypted profile" subtitle="At least two valid WAV, FLAC, or OGG samples · 2–20 seconds each" className="input-panel">
        <form onSubmit={submit}>
          <label className="form-field">Profile display name<input value={displayName} maxLength={100} onChange={event => setDisplayName(event.target.value)} placeholder="Speaker name" /></label>
          <label className="dropzone"><Upload size={20} /><h3>Select enrollment recordings</h3><p>Choose at least two speech samples in WAV, FLAC, or OGG format.</p><input type="file" accept=".wav,.flac,.ogg" multiple onChange={event => setFiles(Array.from(event.target.files || []))} /></label>
          <small>{files.length} sample(s) selected · at least 2 required</small>
          {files.map((file, index) => <div className="selected-file" key={`${file.name}-${index}`}><Fingerprint size={16} /><span>{file.name} · {(file.size / 1024).toFixed(1)} KB</span></div>)}
          <label className="consent-field"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} /> I have the speaker’s consent to process these recordings and store encrypted voice embeddings.</label>
          <button className="btn btn-primary" type="submit" disabled={!canRegister}>{busy ? 'Processing samples…' : 'Create encrypted profile'}</button>
        </form>
      </Panel>
      <Panel title={`Registered profiles (${profiles.length})`} subtitle="Loaded from the same encrypted SQLite database used by the backend">
        {!profiles.length ? <p>{status ? 'No profiles are saved in the active database yet.' : 'Profile list will appear when the API connects.'}</p> : profiles.map(profile => <div className="selected-file" key={profile.profile_id}><Fingerprint size={17} /><span><b>{profile.display_name}</b><small>{profile.sample_count} encrypted samples · {profile.model_id}</small></span><button className="remove-file" title="Delete profile" onClick={() => remove(profile)} disabled={busy}><Trash2 size={15} /></button></div>)}
      </Panel>
    </div>
  </div>
}
