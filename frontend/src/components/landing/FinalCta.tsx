import { Link } from 'react-router'
import { ButtonLink } from '../ui/ButtonLink'

export function FinalCta() {
  return (
    <section className="page py-24 lg:py-32">
      <div className="panel flex flex-col gap-8 px-6 py-9 sm:px-10 lg:flex-row lg:items-center lg:justify-between lg:px-14 lg:py-14">
        <div>
          <h2 className="text-headline">Prepare your data for machine learning</h2>
          <p className="mt-3 max-w-[36em] text-pretty text-muted">
            Upload a CSV with up to 200,000 rows and answer a few short questions.
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-x-7 gap-y-4">
          <ButtonLink to="/signup">Get started</ButtonLink>
          <Link to="/sample-results" className="border-b border-muted pb-0.5 transition-colors hover:border-fg">
            See sample results
          </Link>
        </div>
      </div>
    </section>
  )
}
