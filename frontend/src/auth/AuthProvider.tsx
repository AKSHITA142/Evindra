import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { api } from '../lib/api'
import { AuthContext, type AuthState, type User } from './AuthContext'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null | undefined>(undefined)

  useEffect(() => {
    api<User>('GET', '/auth/me').then(setUser, () => setUser(null))
  }, [])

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
