import { api } from './api'

/** The user's answers. Mirrors Intake in backend/app/schemas.py. */
export type Intake = {
  learning: 'supervised' | 'unsupervised' | 'unknown'
  target: string | null
  problem_type: 'classification' | 'regression' | null
  description: string
  remove_columns: string[]
  split_strategy: 'auto' | 'random' | 'stratified' | 'time' | 'group'
  test_size: number
  time_column: string | null
  group_column: string | null
  model_family: 'linear' | 'tree' | 'unsure'
  worse_mistake: 'missed_positive' | 'false_alarm' | 'none'
  time_limit_minutes: number
  use_ai: boolean
}

export type Job = {
  id: string
  created_at: string
  file_name: string
  file_size: number
  row_count: number
  columns: string[]
  intake: Intake | null
  status: string
  progress: number
  message: string | null
}

export type Preview = { columns: string[]; rows: string[][] }
export type Config = { max_upload_mb: number; max_rows: number; pipeline_connected: boolean }

export const getConfig = () => api<Config>('GET', '/config')
export const getJobs = () => api<Job[]>('GET', '/jobs')
export const getJob = (id: string) => api<Job>('GET', `/jobs/${id}`)
export const getPreview = (id: string) => api<Preview>('GET', `/jobs/${id}/preview`)
export const saveIntake = (id: string, intake: Intake) => api<Job>('PUT', `/jobs/${id}/intake`, intake)
export const startJob = (id: string) => api<Job>('POST', `/jobs/${id}/start`)
export const deleteJob = (id: string) => api<void>('DELETE', `/jobs/${id}`)

const statusLabels: Record<string, string> = {
  created: 'Needs your answers',
  submitted: 'Waiting to start',
  ingesting: 'Reading your file',
  profiling: 'Understanding your data',
  awaiting_input: 'Needs your approval',
  cleaning: 'Cleaning',
  splitting: 'Splitting',
  inspecting: 'Checking the training set',
  deciding: 'Choosing the steps',
  fitting: 'Preparing',
  ranking: 'Comparing models',
  reporting: 'Writing the report',
  done: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled',
}

export const statusLabel = (status: string) => statusLabels[status] ?? status
export const isFinished = (status: string) => ['done', 'failed', 'cancelled'].includes(status)
export const needsUser = (status: string) => ['created', 'awaiting_input', 'failed'].includes(status)

/** Where a job opens: at the questions until they are answered. */
export const jobPath = ({ id, status }: Job) => `/dashboard/jobs/${id}${status === 'created' ? '/intake' : ''}`

export function plural(count: number, word: string) {
  return `${count.toLocaleString('en-US')} ${word}${count === 1 ? '' : 's'}`
}

export function fileSize(bytes: number) {
  if (bytes < 1024) return plural(bytes, 'byte')
  if (bytes < 1024 ** 2) return `${Math.round(bytes / 1024)} KB`
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`
}
