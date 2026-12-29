import { useState, type FormEvent } from 'react'
import { Link } from 'react-router'
import { useAuth } from '../../auth/AuthContext'
import { ApiError } from '../../lib/api'
import { Navbar } from '../layout/Navbar'
import { TextField } from '../ui/TextField'
import { PasswordField } from './PasswordField'

type Mode = 'login' | 'signup'
type Field = 'username' | 'email' | 'password'
type Errors = Partial<Record<Field | 'form', string>>

const copy = {
  login: {
    title: 'Welcome back',
    intro: 'Log in to see your datasets and results.',
    submit: 'Log in',
    busy: 'Logging in…',
    switchText: 'New to Evindra?',
    switchLabel: 'Create an account',
    switchTo: '/signup',
  },
  signup: {
    title: 'Create your account',
    intro: 'Your work is saved here for next time.',
    submit: 'Create account',
    busy: 'Creating account…',
    switchText: 'Already have an account?',
    switchLabel: 'Log in',
    switchTo: '/login',
  },
}

/** Mirrors the rules in backend/app/schemas.py. */
function validate(mode: Mode, { username, email, password }: Record<Field, string>): Errors {
  const errors: Errors = {}
  if (mode === 'signup' && !/^\w{3,30}$/.test(username)) {
    errors.username = 'Use 3 to 30 letters, numbers or underscores.'
  }
  if (!/^\S+@\S+\.\S+$/.test(email)) errors.email = 'Enter an email like name@example.com.'
  if (!password) errors.password = 'Enter your password.'
  else if (mode === 'signup' && password.length < 8) errors.password = 'Use at least 8 characters.'
  return errors
}

export function AuthForm({ mode }: { mode: Mode }) {
  const { logIn, register } = useAuth()
  const [values, setValues] = useState({ username: '', email: '', password: '' })
  const [errors, setErrors] = useState<Errors>({})
  const [busy, setBusy] = useState(false)
  const text = copy[mode]

  const bind = (field: Field) => ({
    name: field,
    value: values[field],
    error: errors[field],
    onChange: (event: { target: { value: string } }) => {
      setValues({ ...values, [field]: event.target.value })
      setErrors({ ...errors, [field]: undefined, form: undefined })
    },
  })

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const details = { ...values, username: values.username.trim(), email: values.email.trim() }

    const found = validate(mode, details)
    setErrors(found)
    const firstInvalid = Object.keys(found)[0]
    if (firstInvalid) {
      form.querySelector<HTMLInputElement>(`[name="${firstInvalid}"]`)?.focus()
      return
    }

    setBusy(true)
    try {
      // On success the GuestOnly guard moves the user to the dashboard.
      if (mode === 'signup') await register(details)
      else await logIn({ email: details.email, password: details.password })
    } catch (error) {
      const { message, field } = error as ApiError
      setErrors({ [field ?? 'form']: message })
      setBusy(false)
    }
  }

  return (
    <>
      <Navbar />
      <main className="page flex min-h-[calc(100svh-4.25rem)] items-center justify-center py-10">
        <div className="panel panel-lit w-full max-w-[430px] p-6 sm:p-9">
          <h1 className="metal-text text-[2.125rem]">{text.title}</h1>
          <p className="mt-1.5 text-muted">{text.intro}</p>

          <form onSubmit={submit} noValidate className="mt-7 grid gap-5">
            {mode === 'signup' && (
              <TextField label="Username" autoComplete="username" autoCapitalize="none" {...bind('username')} />
            )}
            <TextField label="Email" type="email" autoComplete="email" {...bind('email')} />
            <PasswordField
              autoComplete={mode === 'signup' ? 'new-password' : 'current-password'}
              hint={mode === 'signup' ? 'At least 8 characters' : undefined}
              {...bind('password')}
            />
            <p role="alert" className="text-[0.9375rem] text-problem empty:-mt-5">
              {errors.form}
            </p>
            <button type="submit" disabled={busy} className="silver-button w-full cursor-pointer py-3 disabled:cursor-wait disabled:opacity-70">
              {busy ? text.busy : text.submit}
            </button>
            <Link
              to="/"
              className="-mt-2 rounded-[9px] border border-line py-3 text-center text-muted transition-colors hover:border-muted hover:text-fg"
            >
              Cancel
            </Link>
          </form>

          <p className="mt-6 text-[0.9375rem] text-muted">
            {text.switchText}{' '}
            <Link to={text.switchTo} className="border-b border-muted text-fg transition-colors hover:border-fg">
              {text.switchLabel}
            </Link>
          </p>
        </div>
      </main>
    </>
  )
}
