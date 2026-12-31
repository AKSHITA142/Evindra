import { Navigate, Outlet } from 'react-router'
import { AccountButton } from '../components/layout/AccountButton'
import { Navbar } from '../components/layout/Navbar'
import { useAuth } from './AuthContext'

/** Pages inside need a signed-in user. */
export function RequireUser() {
  const { user } = useAuth()
  if (user === undefined) return <Navbar />
  if (!user) return <Navigate to="/login" replace />
  return (
    <>
      <Outlet />
      <AccountButton />
    </>
  )
}

/** Login and signup send people who are already signed in to their dashboard. */
export function GuestOnly() {
  const { user } = useAuth()
  if (user === undefined) return <Navbar />
  return user ? <Navigate to="/dashboard" replace /> : <Outlet />
}
