import axios from 'axios'

// Vite proxies /api to the local FastAPI process during development. Set
// VITE_API_BASE_URL to the deployed API origin for a separate frontend host.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || ''

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 180_000,
})

export async function detectAudio(file) {
  const body = new FormData()
  body.append('file', file)
  const { data } = await apiClient.post('/api/detect', body)
  return data
}

export async function getApiHealth() {
  const { data } = await apiClient.get('/api/health', { timeout: 5000 })
  return data
}

export async function getProfiles() {
  const { data } = await apiClient.get('/api/profiles')
  return data
}

export async function registerProfile(displayName, files) {
  const body = new FormData()
  body.append('display_name', displayName)
  body.append('consent', 'true')
  files.forEach(file => body.append('files', file))
  const { data } = await apiClient.post('/api/profiles', body)
  return data
}

export async function deleteProfile(profileId) {
  const { data } = await apiClient.delete(`/api/profiles/${encodeURIComponent(profileId)}`)
  return data
}

export async function verifyVoice(profileId, file) {
  const body = new FormData()
  body.append('profile_id', profileId)
  body.append('file', file)
  const { data } = await apiClient.post('/api/verification', body)
  return data
}

export async function getHistory(params) {
  const { data } = await apiClient.get('/api/history', { params })
  return data
}
