import { createContext, useContext } from 'react'

export type User = { id: number; username: string; email: string }

export type AuthState = {
  /** `undefined` while we check, `null` when signed out. */
  user: User | null | undefined
  register: (details: { username: string; email: string; password: string }) => Promise<void>
  logIn: (details: { email: string; password: string }) => Promise<void>
  logOut: () => Promise<void>
}

export const AuthContext = createContext<AuthState | null>(null)

export function useAuth() {
  const auth = useContext(AuthContext)
  if (!auth) throw new Error('useAuth must be used inside AuthProvider')
  return auth
}
