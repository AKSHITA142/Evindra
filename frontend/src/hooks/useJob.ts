import { useEffect, useState } from 'react'
import type { ApiError } from '../lib/api'
import { getJob, isFinished, knownJob } from '../lib/jobs'

const REFRESH_MS = 4000

/** Loads one job, starting with what is already known. With `follow`, keeps it up to date until it finishes. */
export function useJob(id: string, follow = false) {
  const [job, setJob] = useState(() => knownJob(id))
  const [error, setError] = useState('')

  useEffect(() => {
    let timer: number | undefined
    let stopped = false

    async function load() {
      try {
        const latest = await getJob(id)
        if (stopped) return
        setJob(latest)
        setError('')
        if (follow && !isFinished(latest.status)) timer = window.setTimeout(load, REFRESH_MS)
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
  }, [id, follow])

  return { job, error }
}
