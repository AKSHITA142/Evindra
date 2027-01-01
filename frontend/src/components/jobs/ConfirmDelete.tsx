import { useState } from 'react'
import type { ApiError } from '../../lib/api'
import { deleteJob, type Job } from '../../lib/jobs'

type Props = { job: Job; onDeleted: () => void; onKeep: () => void }

/** Asks once more, then deletes the dataset with everything that belongs to it. */
export function ConfirmDelete({ job, onDeleted, onKeep }: Props) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function remove() {
    setBusy(true)
    setError('')
    try {
      await deleteJob(job.id)
      onDeleted()
    } catch (failure) {
      setError((failure as ApiError).message)
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
      <p>Delete the file, your answers and the results? This can't be undone.</p>
      <button type="button" disabled={busy} onClick={() => void remove()} className="cursor-pointer rounded-[9px] border border-problem px-4 py-1.5 text-problem disabled:cursor-wait disabled:opacity-70">
        {busy ? 'Deleting…' : 'Delete'}
      </button>
      <button type="button" autoFocus disabled={busy} onClick={onKeep} className="cursor-pointer text-muted hover:text-fg disabled:cursor-wait">
        Keep it
      </button>
      <p role="alert" className="text-problem empty:hidden">
        {error}
      </p>
    </div>
  )
}
