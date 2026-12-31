import { useEffect, useState } from 'react'
import type { ApiError } from '../lib/api'
import { getJob, isFinished, knownJob, type Job } from '../lib/jobs'

const REFRESH_MS = 2500

/** Loads one job, starting with what is already known. With `follow`, keeps it up to date while it is being worked on, and with 'always' also while it waits for the user. */
export function useJob(id: string, follow: boolean | 'always' = false) {
  const [job, setJob] = useState(() => knownJob(id))
  const [error, setError] = useState('')
  const [round, setRound] = useState(0)

  useEffect(() => {
    let timer: number | undefined
    let stopped = false

    async function load() {
      try {
        const latest = await getJob(id)
        if (stopped) return
        setJob(latest)
        setError('')
        if (follow && !isFinished(latest.status) && (follow === 'always' || latest.status !== 'awaiting_input')) timer = window.setTimeout(load, REFRESH_MS)
      } catch (failure) {
        if (stopped) return
        const { status, message } = failure as ApiError
        setError(message)
        if (status === 404) setJob(undefined)
        // The connection or the server is down for now, so keep trying.
        if (follow && (status === 0 || status >= 500)) timer = window.setTimeout(load, REFRESH_MS)
      }
    }

    void load()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [id, follow, round])

  /** Follows the job again after the user did something. */
  function update(latest: Job) {
    setJob(latest)
    setRound((count) => count + 1)
  }

  return { job, error, update }
}
