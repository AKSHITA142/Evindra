import { Link } from 'react-router'

export function Footer() {
  return (
    <footer className="border-t border-line py-7 text-[0.9375rem] text-muted">
      <div className="page flex gap-7">
        <span className="mr-auto">Evindra</span>
        <Link to="/docs" className="transition-colors hover:text-fg">
          Docs
        </Link>
        <Link to="/login" className="transition-colors hover:text-fg">
          Log in
        </Link>
      </div>
    </footer>
  )
}
