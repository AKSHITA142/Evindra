import type { ReactNode } from 'react'
import { Link } from 'react-router'

type Props = { to: string; size?: 'sm' | 'md'; children: ReactNode }

export function ButtonLink({ to, size = 'md', children }: Props) {
  const padding = size === 'sm' ? 'px-4 py-2 text-[0.9375rem]' : 'px-6 py-3'
  return (
    <Link to={to} className={`silver-button ${padding}`}>
      {children}
    </Link>
  )
}
