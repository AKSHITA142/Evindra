import { useAuth } from '../auth/AuthContext'
import { Footer } from '../components/layout/Footer'
import { Navbar } from '../components/layout/Navbar'
import { ResultsView } from '../components/results/ResultsView'
import { ButtonLink } from '../components/ui/ButtonLink'
import { sampleResults } from '../data/sampleResults'
import { usePageTitle } from '../hooks/usePageTitle'

export function SampleResultsPage() {
  usePageTitle('Sample results')
  const { user } = useAuth()
  return (
    <>
      <Navbar />
      <main className="page pt-8 pb-28">
        <div className="mb-12 flex flex-wrap items-center justify-between gap-x-8 gap-y-4 rounded-xl border border-dashed border-problem/60 px-5 py-4">
          <p className="text-pretty">
            <strong className="font-medium text-problem">This is a sample.</strong> The data and scores are made up, to
            show what your results will look like.
          </p>
          <ButtonLink to={user ? '/dashboard/jobs/new' : '/signup'} size="sm">
            {user ? 'Upload data' : "Get started"}
          </ButtonLink>
        </div>
        <ResultsView results={sampleResults} />
      </main>
      <Footer />
    </>
  )
}
