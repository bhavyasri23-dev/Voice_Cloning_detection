import { useEffect, useRef, useState } from 'react'
import {
  AlertCircle, AudioLines, Check, CircleStop, Clock3, FileAudio2,
  Mic, MicOff, Play, ShieldQuestion, Sparkles, Upload, X,
} from 'lucide-react'
import { DemoNotice, EmptyState, PageHeading, Panel, StatusBadge } from '../components/UI'
import { detectAudio, getApiHealth } from '../services/api'

const ACCEPTED = '.wav,.flac,.mp3,.ogg,.m4a'

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const write = (offset, text) => [...text].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)))
  write(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); write(8, 'WAVE')
  write(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true)
  view.setUint16(22, 1, true); view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true)
  write(36, 'data'); view.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const value = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(44 + i * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true)
  }
  return new Blob([buffer], { type: 'audio/wav' })
}

async function recordingToWav(blob) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext
  const context = new AudioContextClass()
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer())
    const mono = new Float32Array(decoded.length)
    for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
      const data = decoded.getChannelData(channel)
      for (let i = 0; i < data.length; i++) mono[i] += data[i] / decoded.numberOfChannels
    }
    return encodeWav(mono, decoded.sampleRate)
  } finally { await context.close() }
}

function formatTime(seconds) {
  const min = Math.floor(seconds / 60).toString().padStart(2, '0')
  const sec = Math.floor(seconds % 60).toString().padStart(2, '0')
  return `${min}:${sec}`
}

function ResultCard({ result }) {
  const verdict = result.verdict || result.prediction || 'UNKNOWN'
  const scores = result.scores || {}
  const confidence = result.confidence ?? result.probability ?? scores.ensemble
  const percent = typeof confidence === 'number' ? `${Math.round(confidence * (confidence <= 1 ? 100 : 1))}%` : '—'
  return (
    <Panel title="Analysis response" subtitle="Returned by the connected API">
      <div className="result-response">
        <div className="result-main"><span className="result-main-icon"><Sparkles size={20} /></span><div><small>MODEL VERDICT</small><StatusBadge status={verdict}>{verdict}</StatusBadge></div><b>{percent}</b></div>
        <div className="result-detail-grid">
          <div><small>PROCESSING TIME</small><b>{result.processing_time_ms ?? result.latency_ms ? `${result.processing_time_ms ?? result.latency_ms} ms` : '—'}</b></div>
          <div><small>MODEL</small><b>{result.model_version || result.model || 'Not reported'}</b></div>
        </div>
        {Object.keys(scores).length > 0 && <div className="score-list"><p>Component scores</p>{Object.entries(scores).map(([name, score]) => <div key={name}><span>{name.replaceAll('_', ' ')}</span><b>{typeof score === 'number' ? `${(score * 100).toFixed(1)}%` : String(score)}</b></div>)}</div>}
        <p className="result-disclaimer"><ShieldQuestion size={14} /> Use this result as a risk signal; verify high-impact requests independently.</p>
      </div>
    </Panel>
  )
}

export default function Detection() {
  const [file, setFile] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [recording, setRecording] = useState(false)
  const [recordSeconds, setRecordSeconds] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [audioUrl, setAudioUrl] = useState('')
  const [apiStatus, setApiStatus] = useState(null)
  const inputRef = useRef(null)
  const recorderRef = useRef(null)
  const streamRef = useRef(null)
  const chunksRef = useRef([])
  const timerRef = useRef(null)

  useEffect(() => () => {
    if (timerRef.current) window.clearInterval(timerRef.current)
    streamRef.current?.getTracks().forEach(track => track.stop())
    if (audioUrl) URL.revokeObjectURL(audioUrl)
  }, [audioUrl])

  useEffect(() => { getApiHealth().then(setApiStatus).catch(() => setApiStatus(null)) }, [])

  function chooseFile(next) {
    if (!next) return
    setFile(next); setResult(null); setError('')
    setAudioUrl(old => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(next) })
  }

  function onInput(event) { chooseFile(event.target.files?.[0]) }

  async function startRecording() {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('Microphone recording is not supported by this browser. Try a recent Chrome, Edge, or Firefox release.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream
      chunksRef.current = []
      const recorder = new MediaRecorder(stream)
      recorderRef.current = recorder
      recorder.ondataavailable = event => { if (event.data.size) chunksRef.current.push(event.data) }
      recorder.onstop = async () => {
        stream.getTracks().forEach(track => track.stop())
        streamRef.current = null
        window.clearInterval(timerRef.current)
        try {
          const wav = await recordingToWav(new Blob(chunksRef.current, { type: recorder.mimeType }))
          chooseFile(new File([wav], `voice-recording-${Date.now()}.wav`, { type: 'audio/wav' }))
        } catch { setError('The browser could not convert this recording. Try uploading a WAV or MP3 file.') }
      }
      recorder.start(); setRecording(true); setRecordSeconds(0)
      timerRef.current = window.setInterval(() => setRecordSeconds(seconds => seconds + 1), 1000)
    } catch (cause) {
      setError(cause?.name === 'NotAllowedError' ? 'Microphone access was denied. Allow access in your browser settings and try again.' : `Could not start the microphone: ${cause.message || 'unknown error'}`)
    }
  }

  function stopRecording() {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
    setRecording(false)
  }

  async function runDetection() {
    if (!file) { setError('Choose an audio file or record a clip first.'); return }
    setError(''); setResult(null); setLoading(true)
    try { setResult(await detectAudio(file)) }
    catch (cause) { setError(cause?.response?.data?.detail || cause.message || 'The analysis request failed.') }
    finally { setLoading(false) }
  }

  return <div>
    <PageHeading eyebrow="AUDIO INSPECTION" title="AI voice detection" description="Upload or record a clip for analysis by the existing RF, calibrated SVM, and CNN detector ensemble." />
    {!apiStatus && <DemoNotice>VoxGuard API is unavailable. Start FastAPI on port 8000 to run detection; this page will not report a result until the backend responds.</DemoNotice>}
    <div className="detection-layout">
      <div className="detection-main-column">
        <Panel title="Audio input" subtitle="Select a recording or capture speech from your microphone" className="input-panel">
          <div className={`dropzone ${isDragging ? 'dropzone-active' : ''}`} onDragOver={event => { event.preventDefault(); setIsDragging(true) }} onDragLeave={() => setIsDragging(false)} onDrop={event => { event.preventDefault(); setIsDragging(false); chooseFile(event.dataTransfer.files?.[0]) }}>
            <input ref={inputRef} type="file" accept={ACCEPTED} onChange={onInput} hidden />
            <div className="drop-icon"><Upload size={21} /></div>
            <h3>Drop an audio file here</h3>
            <p>or <button className="inline-link" onClick={() => inputRef.current?.click()}>browse your device</button></p>
            <small>WAV, FLAC, MP3, OGG, M4A · up to 20 MB</small>
          </div>
          <div className="input-divider"><span />OR RECORD A CLIP<span /></div>
          <div className="record-strip">
            <div className={`mic-orb ${recording ? 'mic-recording' : ''}`}><Mic size={19} /></div>
            <div className="record-copy"><b>{recording ? 'Recording in progress' : 'Use your microphone'}</b><small>{recording ? `Speak naturally · ${formatTime(recordSeconds)}` : 'Your browser will ask for microphone permission'}</small></div>
            {!recording ? <button className="btn btn-outline btn-sm" onClick={startRecording}><Mic size={15} /> Start recording</button> : <button className="btn btn-danger btn-sm" onClick={stopRecording}><CircleStop size={15} /> Stop recording</button>}
          </div>
          {file && <div className="selected-file"><span className="selected-file-icon"><FileAudio2 size={17} /></span><div><b>{file.name}</b><small>{(file.size / 1024 / 1024).toFixed(2)} MB · {file.type || 'Audio file'}</small></div><button className="remove-file" aria-label="Remove file" onClick={() => { setFile(null); setResult(null); setAudioUrl(old => { if (old) URL.revokeObjectURL(old); return '' }) }}><X size={16} /></button></div>}
          {audioUrl && <div className="audio-preview"><div><Play size={14} /><span>Audio preview</span></div><audio controls src={audioUrl} /></div>}
          <div className="input-actions"><p><ShieldQuestion size={14} /> Audio stays in this browser until you choose to send a request.</p><button className="btn btn-primary" onClick={runDetection} disabled={loading || recording}>{loading ? <><span className="spinner" /> Preparing request…</> : <>Detect voice <AudioLines size={16} /></>}</button></div>
          {error && <div className="inline-error"><AlertCircle size={17} /><span>{error}</span></div>}
        </Panel>

        {result ? <ResultCard result={result} /> : <Panel title="Prediction result" subtitle="A verdict will appear here only after a connected API responds."><EmptyState icon={ShieldQuestion} title="No analysis result yet" body="Upload or record audio, then connect the detection endpoint to return REAL, FAKE, or UNCERTAIN." /></Panel>}
      </div>
      <div className="detection-side-column">
        <Panel title="Analysis pipeline" subtitle="System status">
          <div className="pipeline-list"><div className="pipeline-item"><span className="pipeline-step pipeline-muted"><Upload size={15} /></span><div><b>Audio input</b><small>{file ? 'File ready in browser' : 'Waiting for audio'}</small></div><span className="pipeline-state">{file ? <Check size={15} /> : '—'}</span></div><div className="pipeline-line" /><div className="pipeline-item"><span className="pipeline-step"><Sparkles size={15} /></span><div><b>Model inference</b><small>{apiStatus ? 'FastAPI detector ready' : 'API endpoint unavailable'}</small></div><span className={`pipeline-state ${apiStatus ? '' : 'text-amber'}`}>{apiStatus ? 'ON' : 'OFF'}</span></div><div className="pipeline-line" /><div className="pipeline-item"><span className="pipeline-step"><ShieldQuestion size={15} /></span><div><b>Risk response</b><small>{result ? 'Risk signal returned' : 'Awaiting model result'}</small></div><span className="pipeline-state">{result ? 'READY' : '—'}</span></div></div>
        </Panel>
        <Panel title="Analysis details" subtitle="Live metadata is not connected.">
          <div className="detail-list"><div><span>Processing time</span><b>{result?.processing_time_ms ? `${result.processing_time_ms} ms` : '—'}</b></div><div><span>Model version</span><b>{result?.model_version || 'RF + SVM + CNN'}</b></div><div><span>Audio duration</span><b>{result?.duration_sec ? `${result.duration_sec.toFixed(1)} sec` : 'Preview only'}</b></div><div><span>API status</span><b className={apiStatus ? '' : 'text-amber'}>{apiStatus ? 'Connected' : 'Disconnected'}</b></div></div>
          <div className="privacy-note"><Clock3 size={15} /><span>Use the result as one signal. Verify high-impact requests independently.</span></div>
        </Panel>
      </div>
    </div>
  </div>
}
