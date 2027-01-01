import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { useAuth } from '../auth/AuthContext'
import { ConfirmDelete } from '../components/jobs/ConfirmDelete'
import { Navbar } from '../components/layout/Navbar'
import { ButtonLink } from '../components/ui/ButtonLink'
import type { ApiError } from '../lib/api'
import { getJobs, jobPath, knownJobs, needsUser, plural, statusLabel, type Job } from '../lib/jobs'
import { usePageTitle } from '../hooks/usePageTitle'

export function DashboardPage() {
  usePageTitle('Dashboard')
  const { user } = useAuth()
  const [jobs, setJobs] = useState(knownJobs)
  const [error, setError] = useState('')

  useEffect(() => {
    getJobs().then(setJobs, (failure: ApiError) => setError(failure.message))
  }, [])

  return (
    <>
      <Navbar />
      <main className="page py-14 lg:py-20">
        <div className="flex flex-wrap items-center justify-between gap-6">
          <h1 className="text-page">Hello, {user?.username}</h1>
          {jobs && jobs.length > 0 && <ButtonLink to="/dashboard/jobs/new">Upload data</ButtonLink>}
        </div>
        <p role="alert" className="mt-8 text-problem empty:hidden">
          {error}
        </p>
        {!jobs && !error && <p className="mt-12 text-muted">Loading your datasets…</p>}
        {jobs?.length === 0 && (
          <div className="panel mt-10 px-6 py-16 text-center">
            <h2 className="text-title">Start with your first dataset</h2>
            <p className="mt-2 mb-7 text-muted">Upload a CSV and answer a few short questions.</p>
            <ButtonLink to="/dashboard/jobs/new">Upload data</ButtonLink>
            <p className="mt-7">
              <Link to="/sample-results" className="border-b border-muted text-fg transition-colors hover:border-fg">
                See sample results
              </Link>
            </p>
          </div>
        )}
        {jobs && jobs.length > 0 && <JobList jobs={jobs} onDeleted={() => setJobs(knownJobs())} />}
      </main>
    </>
  )
}

function JobList({ jobs, onDeleted }: { jobs: Job[]; onDeleted: () => void }) {
  return (
    <section className="mt-12">
      <h2 className="text-title">Your datasets</h2>
      <ul className="mt-4 overflow-hidden rounded-xl border border-line bg-panel">
        {jobs.map((job) => (
          <JobRow key={job.id} job={job} onDeleted={onDeleted} />
        ))}
      </ul>
    </section>
  )
}

function JobRow({ job, onDeleted }: { job: Job; onDeleted: () => void }) {
  const [asking, setAsking] = useState(false)
  return (
    <li className="border-line not-last:border-b">
      <div className="flex items-stretch">
        <Link
          to={jobPath(job)}
          className="grid min-w-0 flex-1 items-center gap-x-6 gap-y-1 px-5 py-4 transition-colors hover:bg-raised/60 focus-visible:-outline-offset-2 sm:grid-cols-[1fr_auto_11rem]"
        >
          <span className="min-w-0">
            <span className="block truncate font-medium">{job.file_name}</span>
            <span className="text-sm text-muted">
              {plural(job.row_count, 'row')}, {plural(job.columns.length, 'column')}
            </span>
          </span>
          <time dateTime={job.created_at} className="text-sm text-muted">
            {new Date(job.created_at).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })}
          </time>
          <span className={`text-sm sm:text-right ${needsUser(job.status) ? 'text-problem' : 'text-soft'}`}>
            {statusLabel(job.status)}
          </span>
        </Link>
        <button
          type="button"
          aria-label={`Delete ${job.file_name}`}
          aria-expanded={asking}
          onClick={() => setAsking(!asking)}
          className="cursor-pointer border-l border-line px-5 text-sm text-muted transition-colors hover:bg-raised/60 hover:text-problem focus-visible:-outline-offset-2"
        >
          Delete
        </button>
      </div>
      {asking && (
        <div className="border-t border-line bg-raised/40 px-5 py-4">
          <ConfirmDelete job={job} onDeleted={onDeleted} onKeep={() => setAsking(false)} />
        </div>
      )}
    </li>
  )
}
