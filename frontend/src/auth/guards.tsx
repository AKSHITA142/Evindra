import { Navigate, Outlet } from 'react-router'
import { Navbar } from '../components/layout/Navbar'
import { useAuth } from './AuthContext'

/** Pages inside need a signed-in user. */
export function RequireUser() {
  const { user } = useAuth()
  if (user === undefined) return <Navbar />
  return user ? <Outlet /> : <Navigate to="/login" replace />
}

/** Login and signup send people who are already signed in to their dashboard. */
export function GuestOnly() {
  const { user } = useAuth()
  if (user === undefined) return <Navbar />
  return user ? <Navigate to="/dashboard" replace /> : <Outlet />
}
