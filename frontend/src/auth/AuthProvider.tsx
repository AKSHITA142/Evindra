import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { api } from '../lib/api'
import { forgetJobs, getJobs } from '../lib/jobs'
import { AuthContext, type AuthState, type User } from './AuthContext'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null | undefined>(undefined)

  useEffect(() => {
    api<User>('GET', '/auth/me').then(setUser, () => setUser(null))
  }, [])

  // Loads the datasets early, so the dashboard opens at once.
  useEffect(() => {
    if (user) getJobs().catch(() => {}) // the dashboard shows the error
    return forgetJobs
  }, [user])

  const value = useMemo<AuthState>(
    () => ({
      user,
      register: async (details) => setUser(await api<User>('POST', '/auth/register', details)),
      logIn: async (details) => setUser(await api<User>('POST', '/auth/login', details)),
      logOut: async () => {
        await api('POST', '/auth/logout')
        setUser(null)
      },
    }),
    [user],
  )

  return <AuthContext value={value}>{children}</AuthContext>
}
