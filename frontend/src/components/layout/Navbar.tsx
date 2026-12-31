import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router'
import { useAuth } from '../../auth/AuthContext'
import { ButtonLink } from '../ui/ButtonLink'

const quietLink = 'cursor-pointer text-sm text-muted transition-colors hover:text-fg'

function AccountLinks() {
  const { user, logOut } = useAuth()
  const { pathname } = useLocation()

  if (user) {
    const onAccount = pathname === '/dashboard/account'
    const onDashboard = pathname === '/dashboard'
    // A phone has no room for all three. Log out is then on the account and dashboard pages.
    const crowded = !onAccount && !onDashboard
    return (
      <>
        {!onAccount && (
          <Link to="/dashboard/account" className={quietLink}>
            Account
          </Link>
        )}
        <button type="button" onClick={() => void logOut()} className={`${quietLink} ${crowded ? 'max-sm:hidden' : ''}`}>
          Log out
        </button>
        {!onDashboard && (
          <ButtonLink to="/dashboard" size="sm">
            Dashboard
          </ButtonLink>
        )}
      </>
    )
  }
  // The login and signup forms already link to each other.
  if (pathname === '/login' || pathname === '/signup') return null
  return (
    <>
      <Link to="/login" className={quietLink}>
        Log in
      </Link>
      <ButtonLink to="/signup" size="sm">
        Get started
      </ButtonLink>
    </>
  )
}

export function Navbar() {
  const [scrolled, setScrolled] = useState(false)

  useEffect(() => {
    const update = () => setScrolled(window.scrollY > 8)
    update()
    window.addEventListener('scroll', update, { passive: true })
    return () => window.removeEventListener('scroll', update)
  }, [])

  return (
    <nav
      aria-label="Main"
      className={`sticky top-0 z-20 border-b transition-colors duration-200 ${
        scrolled ? 'border-line bg-ink/80 backdrop-blur-lg' : 'border-transparent'
      }`}
    >
      <div className="page flex h-17 items-center gap-5 sm:gap-7">
        <Link to="/" className="mr-auto flex items-center gap-2.5 text-lg font-semibold tracking-[-0.015em]">
          <img src="/logo.png" alt="" width={32} height={32} />
          <span className="max-[359px]:sr-only">Evindra</span>
        </Link>
        <Link to="/docs" className={`${quietLink} max-sm:hidden`}>
          Docs
        </Link>
        <AccountLinks />
      </div>
    </nav>
  )
}
