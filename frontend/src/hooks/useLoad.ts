import { useEffect, useState } from 'react'
import type { ApiError } from '../lib/api'

/** Loads something that belongs to a dataset, once. `load` must be the same function every time. */
export function useLoad<T>(load: (id: string) => Promise<T>, id: string) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState('')

  useEffect(() => {
    let stopped = false
    load(id).then(
      (loaded) => !stopped && setData(loaded),
      (failure: ApiError) => !stopped && setError(failure.message),
    )
    return () => {
      stopped = true
    }
  }, [load, id])

  return { data, error }
}
