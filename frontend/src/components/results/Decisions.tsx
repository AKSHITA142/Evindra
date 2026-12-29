import { useState } from 'react'
import { plural } from '../../lib/jobs'
import type { Decision } from '../../lib/results'
import { Choices } from '../ui/Choices'

const deciders = { rule: 'Rule', llm: 'AI, please review', user: 'You' }

type Show = 'all' | 'llm'

export function Decisions({ decisions }: { decisions: Decision[] }) {
  const [show, setShow] = useState<Show>('all')
  /** The user's replacements, by decision id. */
  const [changes, setChanges] = useState<Record<string, string>>({})

  const byAi = decisions.filter((decision) => decision.decided_by === 'llm')
  const shown = show === 'all' ? decisions : byAi
  const changed = Object.keys(changes).length

  function change({ id, chosen }: Decision, option: string) {
    const { [id]: _, ...others } = changes
    setChanges(option === chosen ? others : { ...others, [id]: option })
  }

  return (
    <section aria-labelledby="decisions-title">
      <h2 id="decisions-title" className="text-section">
        What was decided, and why
      </h2>
      <p className="mt-2 text-pretty text-soft">Open a decision to see the reason or choose something else.</p>
      <div className="mt-5">
        <Choices
          label="Show"
          value={show}
          onChange={setShow}
          options={[
            { value: 'all', label: `All (${decisions.length})` },
            { value: 'llm', label: `Decided by AI (${byAi.length})` },
          ]}
        />
      </div>

      <div className="mt-5 overflow-hidden rounded-xl border border-line bg-panel">
        {shown.map((decision) => {
          const { id, column, chosen, reason, decided_by, alternatives } = decision
          const current = changes[id] ?? chosen
          return (
            <details key={id} className="group border-line not-last:border-b">
              <summary className="grid cursor-pointer list-none grid-cols-[1fr_1.25rem] items-center gap-x-5 gap-y-1 px-5 py-4 transition-colors hover:bg-raised/60 focus-visible:-outline-offset-2 sm:grid-cols-[1fr_auto_1.25rem] [&::-webkit-details-marker]:hidden">
                <span className="min-w-0">
                  <span className="block text-sm break-words text-muted">{column}</span>
                  <span className="block font-medium text-pretty">{current}</span>
                </span>
                <span
                  className={`text-sm max-sm:order-last ${
                    current !== chosen ? 'text-fixed' : decided_by === 'llm' ? 'text-problem' : 'text-muted'
                  }`}
                >
                  {current !== chosen ? 'Changed by you' : deciders[decided_by]}
                </span>
                <svg
                  viewBox="0 0 20 20"
                  aria-hidden="true"
                  className="size-5 fill-none stroke-muted stroke-[1.5] transition-transform group-open:rotate-180"
                >
                  <path d="m5 8 5 5 5-5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </summary>
              <div className="px-5 pb-6">
                <p className="max-w-[40rem] text-pretty text-soft">{reason}</p>
                {alternatives.length > 0 && (
                  <div className="mt-5">
                    <Choices
                      label="What should happen?"
                      value={current}
                      onChange={(option) => change(decision, option)}
                      options={[chosen, ...alternatives].map((option) => ({ value: option, label: option }))}
                    />
                  </div>
                )}
              </div>
            </details>
          )
        })}
      </div>

      <div role="status">
        {changed > 0 && (
          <div className="mt-5 flex flex-wrap items-center justify-between gap-x-8 gap-y-3 rounded-xl border border-fixed/40 px-5 py-4">
            <p className="max-w-[34rem] text-pretty">
              {plural(changed, 'change')}. With your own data, you can run again with this. The same rows stay in the
              training and test sets, so the comparison is fair.
            </p>
            <button type="button" onClick={() => setChanges({})} className="cursor-pointer text-muted transition-colors hover:text-fg">
              Undo
            </button>
          </div>
        )}
      </div>
    </section>
  )
}
