import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { DropZone } from '../components/jobs/DropZone'
import { Navbar } from '../components/layout/Navbar'
import { uploadFile, type ApiError } from '../lib/api'
import { fileSize, getConfig, plural, type Config, type Job } from '../lib/jobs'
import { usePageTitle } from '../hooks/usePageTitle'

export function UploadPage() {
  usePageTitle('Upload data')
  const navigate = useNavigate()
  const [limits, setLimits] = useState<Config>()
  const [file, setFile] = useState<File>()
  const [percent, setPercent] = useState(0)
  const [error, setError] = useState('')
  const running = useRef<AbortController>(null)

  useEffect(() => {
    getConfig().then(setLimits, () => {}) // the server checks the limits as well
    return () => running.current?.abort()
  }, [])

  async function send(chosen: File) {
    setError('')
    if (!chosen.name.toLowerCase().endsWith('.csv')) {
      return setError('Choose a file that ends in .csv. If yours is an Excel file, save it as CSV first.')
    }
    if (chosen.size === 0) return setError('This file is empty.')
    if (limits && chosen.size > limits.max_upload_mb * 1024 ** 2) {
      return setError(`This file is larger than ${limits.max_upload_mb} MB, which is the limit.`)
    }

    setFile(chosen)
    setPercent(0)
    running.current = new AbortController()
    try {
      const job = await uploadFile<Job>('/jobs', chosen, setPercent, running.current.signal)
      navigate(`/dashboard/jobs/${job.id}/intake`, { replace: true })
    } catch (failure) {
      setError((failure as ApiError).message)
      setFile(undefined)
    }
  }

  function cancel() {
    running.current?.abort()
    setFile(undefined)
  }

  return (
    <>
      <Navbar />
      <main className="page max-w-[820px] py-12 lg:py-16">
        <h1 className="text-page">Upload your data</h1>
        <p className="mt-3 text-lead text-pretty text-muted">
          It can be messy. Next, you'll answer a few short questions about it.
        </p>

        <div className="panel panel-lit mt-9 p-4 sm:p-6">
          {file ? (
            <div className="grid justify-items-center px-6 py-14 text-center sm:py-20">
              <p className="max-w-full truncate text-title font-medium">{file.name}</p>
              <p className="mt-1 text-muted">{fileSize(file.size)}</p>
              <progress
                value={percent}
                max={100}
                aria-label="Upload progress"
                className="mt-7 h-1.5 w-full max-w-sm appearance-none overflow-hidden rounded-full [&::-moz-progress-bar]:bg-fg [&::-webkit-progress-bar]:bg-line [&::-webkit-progress-value]:bg-fg"
              />
              <p role="status" className="mt-3 text-sm text-soft">
                {percent < 100 ? 'Uploading…' : 'Checking your file…'}
              </p>
              <button type="button" onClick={cancel} className="mt-6 cursor-pointer text-muted transition-colors hover:text-fg">
                Cancel
              </button>
            </div>
          ) : (
            <DropZone
              onFile={(chosen) => void send(chosen)}
              hint={
                limits
                  ? `CSV, up to ${plural(limits.max_rows, 'row')} and ${limits.max_upload_mb} MB`
                  : 'CSV files only'
              }
            />
          )}
          <p role="alert" className="mt-4 text-center text-problem empty:hidden">
            {error}
          </p>
        </div>

        <p className="mt-6 text-sm text-pretty text-muted">
          The first row should hold the column names.{' '}
          <Link to="/docs#prepare-your-file" className="border-b border-muted text-fg transition-colors hover:border-fg">
            How to prepare your file
          </Link>
        </p>
      </main>
    </>
  )
}
