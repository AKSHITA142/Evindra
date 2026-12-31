import { useEffect, useState } from 'react'
import { Link, Navigate, useNavigate, useParams } from 'react-router'
import { Loading, OpenQuestion } from '../components/approvals/OpenQuestion'
import { Navbar } from '../components/layout/Navbar'
import { ResultsView } from '../components/results/ResultsView'
import { useJob } from '../hooks/useJob'
import { useLoad } from '../hooks/useLoad'
import type { ApiError } from '../lib/api'
import {
  deleteJob, fileSize, fileUrl, getConfig, getResults, isFinished, plural, retryJob, statusLabel, type Intake, type Job,
} from '../lib/jobs'
import { MessagePage } from './MessagePage'
import { usePageTitle } from '../hooks/usePageTitle'

export function JobPage() {
  const { jobId = '' } = useParams()
  const { job, error, update } = useJob(jobId, true)
  usePageTitle(job?.file_name || error)

  if (error && !job) return <MessagePage title={error} />
  if (!job) return <Navbar />
  if (job.status === 'created') return <Navigate to={`/dashboard/jobs/${job.id}/intake`} replace />

  const asking = job.status === 'awaiting_input'
  const done = job.status === 'done'
  const about = `${plural(job.row_count, 'row')}, ${plural(job.columns.length, 'column')}, ${fileSize(job.file_size)}`

  return (
    <>
      <Navbar />
      <main className="page py-12 lg:py-16">
        <Link to="/dashboard" className="text-sm text-muted transition-colors hover:text-fg">
          Back to dashboard
        </Link>
        {asking || done ? (
          <>
            <p className="mt-3 mb-8 break-words text-soft">
              {job.file_name}, {about}
            </p>
            {asking ? <OpenQuestion key={job.id} job={job} onUpdate={update} /> : <FinishedResults job={job} />}
          </>
        ) : (
          <div className="max-w-[820px]">
            <h1 className="mt-3 text-page break-words">{job.file_name}</h1>
            <p className="mt-2 text-muted">{about}</p>
            <StatusPanel job={job} onUpdate={update} />
          </div>
        )}
        <div className="max-w-[820px]">
          {job.intake && <Answers intake={job.intake} />}
          <DeleteButton job={job} />
        </div>
      </main>
    </>
  )
}

function StatusPanel({ job, onUpdate }: { job: Job; onUpdate: (job: Job) => void }) {
  const [connected, setConnected] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    getConfig().then((config) => setConnected(config.pipeline_connected), () => {})
  }, [])

  const waiting = job.status === 'submitted'
  const started = job.progress > 0
  // Each step first opens the saved work again.
  const between = started && (waiting || (job.status === 'ingesting' && !job.message))
  const text =
    job.message ??
    (waiting &&
      (!connected
        ? 'Your file and answers are saved. Data preparation is switched off right now, so this will wait until it is back.'
        : started
          ? 'Your answer is saved. The next step starts when it is your turn.'
          : 'Your file and answers are saved. This starts when it reaches the front of the queue.'))

  async function retry() {
    setBusy(true)
    setError('')
    try {
      onUpdate(await retryJob(job.id))
    } catch (failure) {
      setError((failure as ApiError).message)
    }
    setBusy(false)
  }

  return (
    <section aria-live="polite" className="panel panel-lit mt-9 p-6 sm:p-8">
      <h2 className="text-title">{between ? 'Getting ready for the next step' : statusLabel(job.status)}</h2>
      {text && <p className="mt-1.5 text-pretty text-soft">{text}</p>}
      {!isFinished(job.status) && (started || !waiting) && (
        <>
          <progress
            value={job.progress}
            max={100}
            aria-label="Progress"
            className="mt-5 h-1.5 w-full appearance-none overflow-hidden rounded-full [&::-moz-progress-bar]:bg-fg [&::-webkit-progress-bar]:bg-line [&::-webkit-progress-value]:bg-fg"
          />
          <p className="mt-3 text-sm text-muted">You can close this page. The work continues, and your dashboard shows when you are needed.</p>
        </>
      )}
      {job.status === 'failed' && (
        <button type="button" disabled={busy} onClick={() => void retry()} className="silver-button mt-5 cursor-pointer px-6 py-2.5 disabled:cursor-wait disabled:opacity-70">
          Try again
        </button>
      )}
      <p role="alert" className="mt-3 text-problem empty:hidden">
        {error}
      </p>
    </section>
  )
}

function FinishedResults({ job }: { job: Job }) {
  const { data, error } = useLoad(getResults, job.id)
  if (!data) return <Loading error={error} />
  const nothing = () => {}
  return (
    <ResultsView
      results={data.results}
      review={{ confirmed: true, rounds: data.rounds, can_undo: false, onRun: nothing, onUndo: nothing, onConfirm: nothing }}
      fileUrl={(name) => fileUrl(job.id, name)}
    />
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
      <p>Delete the file, your answers and the results? This can't be undone.</p>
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
