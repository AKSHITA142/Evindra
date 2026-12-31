import { useState, type FormEvent } from 'react'
import { useAuth } from '../auth/AuthContext'
import { PasswordField } from '../components/auth/PasswordField'
import { Navbar } from '../components/layout/Navbar'
import { api, type ApiError } from '../lib/api'
import { usePageTitle } from '../hooks/usePageTitle'

export function AccountPage() {
  usePageTitle('Account')
  const { user } = useAuth()
  return (
    <>
      <Navbar />
      <main className="page max-w-[640px] py-12 lg:py-16">
        <h1 className="text-page">Your account</h1>
        <dl className="mt-8">
          {[
            ['Username', user?.username],
            ['Email', user?.email],
          ].map(([name, value]) => (
            <div key={name} className="grid gap-x-6 border-line py-3 not-last:border-b sm:grid-cols-[12rem_1fr]">
              <dt className="text-muted">{name}</dt>
              <dd className="min-w-0 break-words">{value}</dd>
            </div>
          ))}
        </dl>
        <DeleteAccount email={user?.email} />
      </main>
    </>
  )
}

/** Tells password managers which account the password belongs to. */
function AccountName({ email }: { email?: string }) {
  return <input type="text" name="username" autoComplete="username" value={email ?? ''} readOnly hidden />
}

function DeleteAccount({ email }: { email?: string }) {
  const [asking, setAsking] = useState(false)
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!password) return setError('Enter your password.')
    setBusy(true)
    try {
      await api('POST', '/auth/delete-account', { password })
      window.location.replace('/') // a fresh page, so nothing of the account stays in memory
    } catch (failure) {
      setError((failure as ApiError).message)
      setBusy(false)
    }
  }

  function cancel() {
    setAsking(false)
    setPassword('')
    setError('')
  }

  return (
    <section className="mt-12 border-t border-line pt-9">
      <h2 className="text-title">Delete account</h2>
      <p className="mt-1.5 text-pretty text-muted">
        This removes your account, uploaded files, answers and results. It can't be undone.
      </p>
      {!asking ? (
        <button
          type="button"
          onClick={() => setAsking(true)}
          className="mt-5 cursor-pointer text-problem underline decoration-problem/50 underline-offset-4 transition-colors hover:decoration-problem"
        >
          Delete my account
        </button>
      ) : (
        <form onSubmit={submit} noValidate className="mt-6 grid gap-5">
          <AccountName email={email} />
          <PasswordField
            label="Enter your password to confirm"
            name="password"
            autoComplete="current-password"
            autoFocus
            value={password}
            error={error || undefined}
            onChange={(event) => {
              setPassword(event.target.value)
              setError('')
            }}
          />
          <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
            <button
              type="submit"
              disabled={busy}
              className="cursor-pointer rounded-[9px] border border-problem px-5 py-2.5 text-problem disabled:cursor-wait disabled:opacity-70"
            >
              {busy ? 'Deleting…' : 'Delete my account forever'}
            </button>
            <button type="button" onClick={cancel} className="cursor-pointer text-muted transition-colors hover:text-fg">
              Keep it
            </button>
          </div>
        </form>
      )}
    </section>
  )
}
