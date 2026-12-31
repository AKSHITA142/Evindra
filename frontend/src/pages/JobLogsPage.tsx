import { useLayoutEffect, useRef, useState } from 'react'
import { Link, Navigate, useParams } from 'react-router'
import { Loading } from '../components/approvals/OpenQuestion'
import { LogRow } from '../components/jobs/LogLines'
import { Navbar } from '../components/layout/Navbar'
import { Choices } from '../components/ui/Choices'
import { useJob } from '../hooks/useJob'
import { useLogs } from '../hooks/useLogs'
import { usePageTitle } from '../hooks/usePageTitle'
import { isFinished, isWorking, type Job } from '../lib/jobs'
import { MessagePage } from './MessagePage'

export function JobLogsPage() {
  const { jobId = '' } = useParams()
  const { job, error } = useJob(jobId, 'always')
  usePageTitle(job ? `Live logs, ${job.file_name}` : error)

  if (error && !job) return <MessagePage title={error} />
  if (!job) return <Navbar />
  if (job.status === 'created') return <Navigate to={`/dashboard/jobs/${job.id}/intake`} replace />
  return (
    <>
      <Navbar />
      <main className="page pt-8 pb-8">
        <Logs key={job.id} job={job} />
      </main>
    </>
  )
}

function Logs({ job }: { job: Job }) {
  const { lines, error } = useLogs(job.id, !isFinished(job.status))
  const [show, setShow] = useState<'all' | 'ai'>('all')
  const box = useRef<HTMLDivElement>(null)
  /** New lines pull the list down, unless the user scrolled up to read. */
  const atEnd = useRef(true)

  const shown = lines?.filter((line) => show === 'all' || line.by === 'ai') ?? []
  useLayoutEffect(() => {
    if (atEnd.current && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [shown.length, show])

  const working = isWorking(job.status)
  const waiting = job.status === 'awaiting_input'
  return (
    <>
      <Link to={`/dashboard/jobs/${job.id}`} className="text-sm text-muted transition-colors hover:text-fg">
        Back to the dataset
      </Link>
      <h1 className="mt-3 text-page">Live logs</h1>
      <p className="mt-2 max-w-[42rem] text-pretty break-words text-muted">
        What happens to {job.file_name}, step by step: what the AI looks at, what it chooses and why.
      </p>

      <div className="mt-6 mb-5 flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
        <Choices
          label="Show"
          value={show}
          onChange={(value) => {
            atEnd.current = true
            setShow(value)
          }}
          options={[
            { value: 'all', label: 'Everything' },
            { value: 'ai', label: 'Only the AI' },
          ]}
        />
        <p role="status" className="flex items-center gap-2.5 text-soft">
          {working && <span aria-hidden="true" className="size-2 animate-pulse rounded-full bg-fixed" />}
          {working ? 'Working now' : waiting ? 'Waiting for your answer' : job.status === 'done' ? 'Finished' : 'Stopped'}
          {waiting && (
            <Link to={`/dashboard/jobs/${job.id}`} className="silver-button ml-2 px-5 py-2">
              Answer now
            </Link>
          )}
        </p>
      </div>

      {!lines ? (
        <Loading error={error} />
      ) : (
        <>
          <div
            ref={box}
            role="log"
            aria-label="Live logs"
            tabIndex={0}
            onScroll={({ currentTarget: { scrollTop, scrollHeight, clientHeight } }) => {
              atEnd.current = scrollHeight - scrollTop - clientHeight < 40
            }}
            className="h-[calc(100dvh-26rem)] min-h-80 overflow-y-auto rounded-xl border border-line bg-panel px-5 py-3"
          >
            {shown.length ? (
              <ol className="divide-y divide-line/60">
                {shown.map((line) => (
                  <LogRow key={lines.indexOf(line)} line={line} />
                ))}
              </ol>
            ) : (
              <p className="py-2.5 text-muted">
                {show === 'ai' && lines.length ? 'The AI has not done anything here yet.' : working ? 'The first lines appear when the work starts.' : 'There are no logs for this dataset.'}
              </p>
            )}
          </div>
          <p role="alert" className="mt-3 text-problem empty:hidden">
            {error}
          </p>
        </>
      )}
    </>
  )
}
