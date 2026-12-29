export class ApiError extends Error {
  readonly status: number
  /** The form field the error belongs to, when there is one. */
  readonly field?: string

  constructor(status: number, message: string, field?: string) {
    super(message)
    this.status = status
    this.field = field
  }
}

const UNREACHABLE = "Evindra can't be reached right now. Try again in a moment."

export async function api<T>(method: 'GET' | 'POST' | 'PUT' | 'DELETE', path: string, body?: unknown): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new ApiError(0, UNREACHABLE)
  }

  if (response.status === 204) return undefined as T
  const data = await response.json().catch(() => null)
  if (response.ok) return data as T
  throw toError(response.status, data)
}

type ErrorBody = { detail?: string | { message?: string; field?: string } } | null

function toError(status: number, body: ErrorBody) {
  if (status >= 500) return new ApiError(status, UNREACHABLE)
  const detail = body?.detail
  if (typeof detail === 'string') return new ApiError(status, detail)
  if (detail?.message) return new ApiError(status, detail.message, detail.field)
  return new ApiError(status, 'Check your details and try again.')
}

/** Like `api`, but reports how much of the file has been sent, which fetch can't do. */
export function uploadFile<T>(path: string, file: File, onProgress: (percent: number) => void, signal: AbortSignal) {
  return new Promise<T>((resolve, reject) => {
    const form = new FormData()
    form.append('file', file)

    const request = new XMLHttpRequest()
    request.open('POST', `/api${path}`)
    request.responseType = 'json'
    request.upload.onprogress = (event) => onProgress(Math.round((event.loaded / event.total) * 100))
    request.onload = () =>
      request.status < 300 ? resolve(request.response as T) : reject(toError(request.status, request.response))
    request.onerror = () => reject(new ApiError(0, UNREACHABLE))
    signal.addEventListener('abort', () => request.abort())
    request.send(form)
  })
}
