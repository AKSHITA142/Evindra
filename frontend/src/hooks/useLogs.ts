import { useEffect, useRef, useState } from 'react'
import type { ApiError } from '../lib/api'
import { getLogs, type LogLine } from '../lib/jobs'

const REFRESH_MS = 2000

/** The live log of one job. While `active`, asks for the new lines again and again. */
export function useLogs(id: string, active: boolean) {
  const [lines, setLines] = useState<LogLine[]>()
  const [error, setError] = useState('')
  const count = useRef(0)

  useEffect(() => {
    let timer: number | undefined
    let stopped = false

    async function load() {
      try {
        const fresh = await getLogs(id, count.current)
        if (stopped) return
        count.current += fresh.length
        setLines((old = []) => (fresh.length || !old.length ? [...old, ...fresh] : old))
        setError('')
      } catch (failure) {
        if (stopped) return
        const { status, message } = failure as ApiError
        setError(message)
        if (status !== 0 && status < 500) return
      }
      if (active) timer = window.setTimeout(load, REFRESH_MS)
    }

    void load()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [id, active])

  return { lines, error }
}
