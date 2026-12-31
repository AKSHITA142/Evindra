import type { ReactNode } from 'react'
import type { Improve } from '../../lib/results'

/** The ranges to try, for people who want to tune the best model on their own. Closed at first, because most don't need it. */
export function ImproveFurther({ improve }: { improve: Improve }) {
  const { model, file, settings, tips } = improve
  return (
    <section>
      <details className="group overflow-hidden rounded-xl border border-line bg-panel">
        <summary className="grid cursor-pointer list-none grid-cols-[1fr_1.25rem] items-center gap-x-5 px-5 py-4 transition-colors hover:bg-raised/60 focus-visible:-outline-offset-2 [&::-webkit-details-marker]:hidden">
          <span>
            <h2 className="text-title">Want to improve it further?</h2>
            <span className="mt-0.5 block text-sm text-pretty text-muted">Optional. The best range for each setting of the model.</span>
          </span>
          <svg viewBox="0 0 20 20" aria-hidden="true" className="size-5 fill-none stroke-muted stroke-[1.5] transition-transform group-open:rotate-180">
            <path d="m5 8 5 5 5-5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </summary>

        <div className="grid gap-8 px-5 pt-2 pb-6">
          <p className="max-w-[40rem] text-pretty text-soft">
            These are the settings of {model}. If you want to change a value, try it inside the range below. It may improve
            the model, but the gain can be small.
          </p>

          <ul>
            {settings.map(({ name, label, about, best, tested, next }) => (
              <li key={name} className="grid gap-x-6 gap-y-2 border-line py-4 first:pt-0 not-last:border-b sm:grid-cols-[1fr_7rem_10rem]">
                <div>
                  <p className="font-medium">{label}</p>
                  <p className="text-sm text-pretty text-muted">{about}</p>
                </div>
                <Value title="Best so far">{best}</Value>
                <Value title="Recommended range">
                  {next}
                  {!tested && <span className="block text-sm text-muted">Not tested yet</span>}
                </Value>
              </li>
            ))}
          </ul>

          <ul className="grid max-w-[40rem] list-disc gap-2 pl-5 text-pretty text-soft marker:text-muted">
            {tips.map((tip) => (
              <li key={tip}>{tip}</li>
            ))}
            <li>
              Compare settings with {file} only. Use the test file once, at the very end. Otherwise the score looks better than
              it is.
            </li>
          </ul>
        </div>
      </details>
    </section>
  )
}

function Value({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <p className="text-sm text-muted">{title}</p>
      <p>{children}</p>
    </div>
  )
}
