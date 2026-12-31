import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router'
import { useAuth } from '../../auth/AuthContext'
import { ButtonLink } from '../ui/ButtonLink'
import { PhoneMenu } from './PhoneMenu'

const quietLink = 'cursor-pointer text-sm text-muted transition-colors hover:text-fg max-sm:hidden'

/** Wide screens show every link. Phones show the button, and the rest in a menu. */
function NavLinks() {
  const { user, logOut } = useAuth()
  const { pathname } = useLocation()

  if (user) {
    return (
      <>
        <Link to="/docs" className={quietLink}>
          Docs
        </Link>
        <Link to="/dashboard/account" className={quietLink}>
          Account
        </Link>
        <button type="button" onClick={() => void logOut()} className={quietLink}>
          Log out
        </button>
        {pathname !== '/dashboard' && (
          <ButtonLink to="/dashboard" size="sm">
            Dashboard
          </ButtonLink>
        )}
        <PhoneMenu
          items={[
            { label: 'Docs', to: '/docs' },
            { label: 'Account', to: '/dashboard/account' },
            { label: 'Log out', onClick: () => void logOut() },
          ]}
        />
      </>
    )
  }

  // Still checking who this is. Login links would flash by for people who are signed in.
  if (user === undefined && pathname.startsWith('/dashboard')) return null

  // The login and signup forms already link to each other.
  const onForm = pathname === '/login' || pathname === '/signup'
  return (
    <>
      <Link to="/docs" className={quietLink}>
        Docs
      </Link>
      {!onForm && (
        <>
          <Link to="/login" className={quietLink}>
            Log in
          </Link>
          <ButtonLink to="/signup" size="sm">
            Get started
          </ButtonLink>
        </>
      )}
      <PhoneMenu
        items={[
          { label: 'Docs', to: '/docs' },
          { label: 'Sample results', to: '/sample-results' },
          ...(onForm ? [] : [{ label: 'Log in', to: '/login' }]),
        ]}
      />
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
      <div className="page flex h-17 items-center gap-3 sm:gap-7">
        <Link to="/" className="mr-auto flex items-center gap-2.5 text-lg font-semibold tracking-[-0.015em]">
          <img src="/logo.png" alt="" width={32} height={32} />
          <span className="max-[339px]:sr-only">Evindra</span>
        </Link>
        <NavLinks />
      </div>
    </nav>
  )
}
