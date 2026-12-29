import { Link } from 'react-router'
import { useAuth } from '../../auth/AuthContext'

const footerLink = 'transition-colors hover:text-fg'

export function Footer() {
  const { user } = useAuth()

  return (
    <footer className="border-t border-line py-8 text-sm text-muted">
      <div className="page flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
        <p>
          <span className="font-semibold text-fg">Evindra</span>
          <span className="mt-1 block">Prepares raw data for machine learning.</span>
        </p>
        <nav aria-label="Footer" className="flex gap-7">
          <Link to="/docs" className={footerLink}>
            Docs
          </Link>
          <Link to="/sample-results" className={footerLink}>
            Sample results
          </Link>
          <Link to={user ? '/dashboard' : '/login'} className={footerLink}>
            {user ? 'Dashboard' : 'Log in'}
          </Link>
        </nav>
      </div>
    </footer>
  )
}
