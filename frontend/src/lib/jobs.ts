import { api, uploadFile } from './api'
import type { Question } from './approvals'
import type { Reviewed } from './results'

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

/** One thing that happened. Mirrors Log.write in backend/pipeline/live.py. */
export type LogLine = {
  time: string
  by: 'step' | 'ai' | 'rule' | 'default' | 'user' | 'models'
  title: string
  text: string
  /** How sure the AI is, from 0 to 1. */
  sure?: number
}

export type Preview = { columns: string[]; rows: string[][] }
export type Config = { max_upload_mb: number; max_rows: number; pipeline_connected: boolean }

export const getConfig = () => api<Config>('GET', '/config')
export const getPreview = (id: string) => api<Preview>('GET', `/jobs/${id}/preview`)

/** What was loaded before, newest first. Pages show it at once while they ask for the latest. */
type Known = { jobs?: Job[]; loading?: Promise<Job[]> }
let known: Known = {}

export const knownJobs = () => known.jobs
export const knownJob = (id: string) => known.jobs?.find((job) => job.id === id)

/** Must run when another person may use the page, such as after logging out. */
export function forgetJobs() {
  known = {}
}

/** Pages that ask at the same time share one request. */
export function getJobs(): Promise<Job[]> {
  const mine = known // so a late answer can't end up with the next person's jobs
  mine.loading ??= api<Job[]>('GET', '/jobs')
    .then((jobs) => (mine.jobs = jobs))
    .finally(() => (mine.loading = undefined))
  return mine.loading
}

async function remember(request: Promise<Job>) {
  const mine = known
  const job = await request
  if (mine.jobs?.some(({ id }) => id === job.id)) {
    mine.jobs = mine.jobs.map((other) => (other.id === job.id ? job : other))
  } else {
    mine.jobs &&= [job, ...mine.jobs]
  }
  return job
}

export const getJob = (id: string) => remember(api('GET', `/jobs/${id}`))
export const saveIntake = (id: string, intake: Intake) => remember(api('PUT', `/jobs/${id}/intake`, intake))
export const startJob = (id: string) => remember(api('POST', `/jobs/${id}/start`))
export const retryJob = (id: string) => remember(api('POST', `/jobs/${id}/retry`))
export const getQuestion = (id: string) => api<Question>('GET', `/jobs/${id}/question`)
export const answerQuestion = (id: string, question_id: string, answer: object) =>
  remember(api('POST', `/jobs/${id}/answer`, { question_id, answer }))
export const getResults = (id: string) => api<Reviewed>('GET', `/jobs/${id}/results`)
/** The lines that come after the first `after` lines. */
export const getLogs = (id: string, after: number) => api<LogLine[]>('GET', `/jobs/${id}/logs?after=${after}`)
export const fileUrl = (id: string, name: string) => `/api/jobs/${id}/files/${name}`
export const uploadJob = (file: File, onProgress: (percent: number) => void, signal: AbortSignal) =>
  remember(uploadFile('/jobs', file, onProgress, signal))

export async function deleteJob(id: string) {
  const mine = known
  await api('DELETE', `/jobs/${id}`)
  mine.jobs = mine.jobs?.filter((job) => job.id !== id)
}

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
export const isWorking = (status: string) => !isFinished(status) && !needsUser(status)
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
