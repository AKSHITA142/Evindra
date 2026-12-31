import { useEffect, useRef } from 'react'
import { Link } from 'react-router'
import { DocsMenu } from '../components/docs/DocsMenu'
import { docsSections } from '../components/docs/sections'
import { Footer } from '../components/layout/Footer'
import { Navbar } from '../components/layout/Navbar'
import { useActiveStep } from '../hooks/useActiveStep'
import { usePageTitle } from '../hooks/usePageTitle'

export function DocsPage() {
  usePageTitle('Docs')
  const article = useRef<HTMLElement>(null)
  const active = useActiveStep(article, 0.35)

  // The browser looks for the #section before React has drawn it, so repeat the jump.
  useEffect(() => {
    const id = window.location.hash.slice(1)
    if (id) document.getElementById(id)?.scrollIntoView()
  }, [])

  return (
    // A plain background: this page is for reading, so it goes without the glow.
    <div className="bg-ink">
      <Navbar />
      <main className="page pt-12 pb-28 lg:pt-20 lg:pb-40">
        <Link to="/" className="text-sm text-muted transition-colors hover:text-fg">
          <span aria-hidden="true">← </span>Back to home
        </Link>
        <h1 className="mt-4 text-page">How Evindra works</h1>
        <p className="mt-4 max-w-[34em] text-lead text-pretty text-muted">
          What to upload, what happens to your data, and how every choice is made.
        </p>
        <div className="mt-10 grid gap-10 lg:mt-16 lg:grid-cols-[230px_minmax(0,54rem)] lg:gap-16">
          <DocsMenu activeId={docsSections[active].id} />
          <article ref={article} className="grid gap-16 lg:gap-20">
            {docsSections.map(({ id, title, content }) => (
              <section key={id} id={id} data-step aria-labelledby={`${id}-title`} className="scroll-mt-26">
                <h2 id={`${id}-title`} className="text-section">
                  {title}
                </h2>
                {content}
              </section>
            ))}
          </article>
        </div>
      </main>
      <Footer />
    </div>
  )
}
