import { Link } from 'react-router'
import { ButtonLink } from '../ui/ButtonLink'

export function Hero() {
  return (
    <header
      data-step
      className="flex flex-col justify-center pt-14 pb-12 lg:col-start-1 lg:min-h-[calc(100vh-4.25rem)] lg:pt-0 lg:pb-17"
    >
      <h1 className="metal-text text-[clamp(2.6rem,4.7vw,4.1rem)]">
        <span className="block">Raw CSV in.</span> Train and test sets you can trust.
      </h1>
      <p className="mt-6 mb-9 max-w-[29em] text-[1.1875rem] text-pretty text-muted">
        Upload a messy dataset. Evindra cleans it, splits it and gets it ready for machine learning, and
        explains every step.
      </p>
      <div className="flex flex-wrap items-center gap-x-7 gap-y-4">
        <ButtonLink to="/signup">Let's start</ButtonLink>
        <Link
          to="/docs"
          className="border-b border-muted pb-0.5 transition-colors hover:border-fg"
        >
          Read the docs
        </Link>
      </div>
    </header>
  )
}
