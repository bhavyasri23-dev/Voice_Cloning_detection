import axios from 'axios'

// Configure these only after the matching FastAPI routes are implemented.
// The existing backend currently exposes different routes, so this starter is
// deliberately disconnected and will not claim that analysis succeeded.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || ''
const API_ENABLED = import.meta.env.VITE_API_ENABLED === 'true'

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30_000,
})

function requireApi() {
  if (!API_ENABLED || !API_BASE_URL) {
    throw new Error('Backend is not connected. No audio was sent or analysed.')
  }
}

export async function detectAudio(file) {
  requireApi()
  const body = new FormData()
  body.append('file', file)
  const { data } = await apiClient.post('/api/detect', body)
  return data
}

export async function analyzeSecurity(payload) {
  requireApi()
  const { data } = await apiClient.post('/api/security/analyze', payload)
  return data
}

export async function getHistory(params) {
  requireApi()
  const { data } = await apiClient.get('/api/history', { params })
  return data
}

export async function getModelMetrics() {
  requireApi()
  const { data } = await apiClient.get('/api/model/metrics')
  return data
}

export const isApiConfigured = () => API_ENABLED && Boolean(API_BASE_URL)
