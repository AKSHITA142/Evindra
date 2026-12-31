import { useEffect, useState } from 'react'
import { Link, Navigate, useNavigate, useParams } from 'react-router'
import { Navbar } from '../components/layout/Navbar'
import { useJob } from '../hooks/useJob'
import type { ApiError } from '../lib/api'
import { deleteJob, fileSize, getConfig, isFinished, plural, statusLabel, type Intake, type Job } from '../lib/jobs'
import { MessagePage } from './MessagePage'
import { usePageTitle } from '../hooks/usePageTitle'

export function JobPage() {
  const { jobId = '' } = useParams()
  const { job, error } = useJob(jobId, true)
  usePageTitle(job?.file_name || error)

  if (error && !job) return <MessagePage title={error} />
  if (!job) return <Navbar />
  if (job.status === 'created') return <Navigate to={`/dashboard/jobs/${job.id}/intake`} replace />

  return (
    <>
      <Navbar />
      <main className="page max-w-[820px] py-12 lg:py-16">
        <Link to="/dashboard" className="text-sm text-muted transition-colors hover:text-fg">
          Back to dashboard
        </Link>
        <h1 className="mt-3 text-page break-words">{job.file_name}</h1>
        <p className="mt-2 text-muted">
          {plural(job.row_count, 'row')}, {plural(job.columns.length, 'column')}, {fileSize(job.file_size)}
        </p>

        <StatusPanel job={job} />
        {job.intake && <Answers intake={job.intake} />}
        <DeleteButton job={job} />
      </main>
    </>
  )
}

function StatusPanel({ job }: { job: Job }) {
  const [connected, setConnected] = useState(true)
  useEffect(() => {
    getConfig().then((config) => setConnected(config.pipeline_connected), () => {})
  }, [])

  const waiting = job.status === 'submitted'
  const text =
    job.message ??
    (waiting &&
      (connected
        ? 'Your file and answers are saved. This starts when it reaches the front of the queue.'
        : 'Your file and answers are saved. Data preparation isn’t available yet, so this will wait until it is.'))

  return (
    <section aria-live="polite" className="panel panel-lit mt-9 p-6 sm:p-8">
      <h2 className="text-title">{statusLabel(job.status)}</h2>
      {text && <p className="mt-1.5 text-pretty text-soft">{text}</p>}
      {waiting && (
        <p className="mt-4">
          <Link to="/sample-results" className="border-b border-muted text-fg transition-colors hover:border-fg">
            See sample results
          </Link>
        </p>
      )}
      {!waiting && !isFinished(job.status) && (
        <progress
          value={job.progress}
          max={100}
          aria-label="Progress"
          className="mt-5 h-1.5 w-full appearance-none overflow-hidden rounded-full [&::-moz-progress-bar]:bg-fg [&::-webkit-progress-bar]:bg-line [&::-webkit-progress-value]:bg-fg"
        />
      )}
    </section>
  )
}

const words = {
  learning: { supervised: 'Predict something', unsupervised: 'Find groups', unknown: 'Not sure yet' },
  problem: { classification: 'A category', regression: 'A number' },
  split: { auto: 'Automatic', random: 'Random', stratified: 'Balanced', time: 'By time', group: 'By group' },
  model: { linear: 'Linear', tree: 'Tree-based', unsure: 'Not sure' },
  mistake: { missed_positive: 'A miss', false_alarm: 'A false alarm', none: 'No preference' },
}

function Answers({ intake }: { intake: Intake }) {
  const splitColumn = intake.time_column ?? intake.group_column
  const rows: [string, string][] = [['Goal', words.learning[intake.learning]]]
  if (intake.learning === 'supervised') {
    rows.push(['Column to predict', intake.target ?? 'AI will suggest one'])
    rows.push(['It holds', intake.problem_type ? words.problem[intake.problem_type] : 'Not sure yet'])
  }
  if (intake.description) rows.push(['About the data', intake.description])
  rows.push(
    ['Left out', intake.remove_columns.join(', ') || 'Nothing'],
    ['Split', words.split[intake.split_strategy] + (splitColumn ? `, using ${splitColumn}` : '')],
    ['Test set', `${Math.round(intake.test_size * 100)}%`],
    ['Kind of model', words.model[intake.model_family]],
    ['Worse mistake', words.mistake[intake.worse_mistake]],
    ['Time limit', plural(intake.time_limit_minutes, 'minute')],
    ['AI help', intake.use_ai ? 'On' : 'Off'],
  )
  return (
    <section className="mt-12">
      <h2 className="text-title">Your answers</h2>
      <dl className="mt-4">
        {rows.map(([question, answer]) => (
          <div key={question} className="grid gap-x-6 border-line py-3 not-last:border-b sm:grid-cols-[12rem_1fr]">
            <dt className="text-muted">{question}</dt>
            <dd className="min-w-0 break-words whitespace-pre-line">{answer}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

function DeleteButton({ job }: { job: Job }) {
  const navigate = useNavigate()
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function remove() {
    setBusy(true)
    try {
      await deleteJob(job.id)
      navigate('/dashboard', { replace: true })
    } catch (failure) {
      setError((failure as ApiError).message)
      setBusy(false)
    }
  }

  if (!asking) {
    return (
      <button type="button" onClick={() => setAsking(true)} className="mt-10 cursor-pointer text-muted transition-colors hover:text-problem">
        Delete this dataset
      </button>
    )
  }
  return (
    <div className="mt-10 flex flex-wrap items-center gap-x-6 gap-y-3">
      <p>Delete the file and your answers? This can't be undone.</p>
      <button type="button" disabled={busy} onClick={() => void remove()} className="cursor-pointer rounded-[9px] border border-problem px-4 py-1.5 text-problem disabled:cursor-wait disabled:opacity-70">
        {busy ? 'Deleting…' : 'Delete'}
      </button>
      <button type="button" autoFocus onClick={() => setAsking(false)} className="cursor-pointer text-muted hover:text-fg">
        Keep it
      </button>
      <p role="alert" className="text-problem empty:hidden">
        {error}
      </p>
    </div>
  )
}
