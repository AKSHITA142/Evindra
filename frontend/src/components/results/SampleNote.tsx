import type { ReactNode } from 'react'
import { useAuth } from '../../auth/AuthContext'
import { ButtonLink } from '../ui/ButtonLink'

/** The line on top of every sample page, so nobody takes it for real data. */
export function SampleNote({ children }: { children: ReactNode }) {
  const { user } = useAuth()
  return (
    <div className="mb-10 flex flex-wrap items-center justify-between gap-x-8 gap-y-4 rounded-xl border border-dashed border-problem/60 px-5 py-4">
      <p className="max-w-[46rem] text-pretty">
        <strong className="font-medium text-problem">This is a sample.</strong> {children}
      </p>
      <ButtonLink to={user ? '/dashboard/jobs/new' : '/signup'} size="sm">
        {user ? 'Upload data' : 'Get started'}
      </ButtonLink>
    </div>
  )
}
