import { Link } from 'react-router'
import { ButtonLink } from '../ui/ButtonLink'

const facts = ['No code needed', 'You approve the key decisions', 'Top 5 models ranked']

export function Hero() {
  return (
    <header
      data-step
      className="flex flex-col justify-center pt-14 pb-12 lg:col-start-1 lg:min-h-[calc(100vh-4.25rem)] lg:pt-0 lg:pb-17"
    >
      <h1 className="text-display">
        <span className="block">Stop cleaning data.</span> Start building models.
      </h1>
      <p className="mt-4 mb-8 max-w-[27em] text-body text-pretty text-soft">
        Upload your raw CSV. Evindra cleans it for you and explains every change.
      </p>
      <div className="flex flex-wrap items-center gap-x-7 gap-y-4">
        <ButtonLink to="/signup">Get started</ButtonLink>
        <Link
          to="/sample-results"
          className="border-b border-muted pb-0.5 transition-colors hover:border-fg"
        >
          See sample results
        </Link>
      </div>
      <ul className="mt-9 grid gap-2 text-sm text-muted">
        {facts.map((fact) => (
          <li key={fact} className="flex items-center gap-2">
            <svg viewBox="0 0 16 16" aria-hidden="true" className="size-4 fill-none stroke-fixed stroke-[1.75]">
              <path d="m3.5 8.5 3 3 6-7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            {fact}
          </li>
        ))}
      </ul>
    </header>
  )
}
