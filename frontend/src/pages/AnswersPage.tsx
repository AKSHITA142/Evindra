import { useEffect, useState } from 'react'
import { Navigate, useParams } from 'react-router'
import { AnswersForm } from '../components/jobs/AnswersForm'
import { Navbar } from '../components/layout/Navbar'
import { useJob } from '../hooks/useJob'
import { getPreview, plural, type Preview } from '../lib/jobs'
import { MessagePage } from './MessagePage'
import { usePageTitle } from '../hooks/usePageTitle'

export function AnswersPage() {
  const { jobId = '' } = useParams()
  const { job, error } = useJob(jobId)
  usePageTitle(job?.file_name || error)
  const [preview, setPreview] = useState<Preview>()

  useEffect(() => {
    getPreview(jobId).then(setPreview, () => {}) // the questions work without it
  }, [jobId])

  if (error) return <MessagePage title={error} />
  if (!job) return <Navbar />
  if (job.status !== 'created') return <Navigate to={`/dashboard/jobs/${job.id}`} replace />

  return (
    <>
      <Navbar />
      <main className="page max-w-[940px] py-12 lg:py-16">
        <h1 className="text-page">Tell us about your data</h1>
        <p className="mt-3 text-body break-words text-muted">
          {job.file_name}, {plural(job.row_count, 'row')}, {plural(job.columns.length, 'column')}
        </p>
        <AnswersForm job={job} preview={preview} />
      </main>
    </>
  )
}
