import { useEffect, useState } from 'react'
import type { ApiError } from '../lib/api'
import { getJob, isFinished, type Job } from '../lib/jobs'

const REFRESH_MS = 4000

/** Loads one job. With `follow`, keeps it up to date until it finishes. */
export function useJob(id: string, follow = false) {
  const [job, setJob] = useState<Job>()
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
        if (!stopped) setError((failure as ApiError).message)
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
