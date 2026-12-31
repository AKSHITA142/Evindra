import { useState } from 'react'
import { plural } from '../../lib/jobs'
import { needsReview, optionLabel, type Decision, type Review } from '../../lib/results'
import { Choices } from '../ui/Choices'

type Show = 'all' | 'review'

type Props = { decisions: Decision[]; review?: Review }

export function Decisions({ decisions, review }: Props) {
  const confirmed = review?.confirmed ?? false
  const [show, setShow] = useState<Show>('all')
  /** The user's replacements, by decision id. */
  const [changes, setChanges] = useState<Record<string, string>>({})

  const toReview = decisions.filter(needsReview)
  const shown = show === 'all' ? decisions : toReview
  const changed = Object.keys(changes).length

  function change({ id, chosen }: Decision, option: string) {
    const { [id]: _, ...others } = changes
    setChanges(option === chosen ? others : { ...others, [id]: option })
  }

  function decider({ decided_by, confidence }: Decision) {
    if (decided_by === 'user') return 'You'
    if (decided_by === 'rule') return 'Rule'
    const who = decided_by === 'default' ? 'Safe default' : confidence === undefined ? 'AI' : `AI, ${Math.round(confidence * 100)}% sure`
    return confirmed ? who : `${who}, please review`
  }

  return (
    <section aria-labelledby="decisions-title">
      <h2 id="decisions-title" className="scroll-mt-24 text-section">
        What was decided, and why
      </h2>
      <p className="mt-2 text-pretty text-soft">{confirmed ? 'Open a decision to see the reason.' : 'Open a decision to see the reason or choose something else.'}</p>
      <div className="mt-5">
        <Choices
          label="Show"
          value={show}
          onChange={setShow}
          options={[
            { value: 'all', label: `All (${decisions.length})` },
            { value: 'review', label: `Please review (${toReview.length})` },
          ]}
        />
      </div>

      <div className="mt-5 overflow-hidden rounded-xl border border-line bg-panel">
        {shown.map((decision) => {
          const { id, column, chosen, reason, value, options } = decision
          const current = changes[id] ?? chosen
          return (
            <details key={id} className="group border-line not-last:border-b">
              <summary className="grid cursor-pointer list-none grid-cols-[1fr_1.25rem] items-center gap-x-5 gap-y-1 px-5 py-4 transition-colors hover:bg-raised/60 focus-visible:-outline-offset-2 sm:grid-cols-[1fr_auto_1.25rem] [&::-webkit-details-marker]:hidden">
                <span className="min-w-0">
                  <span className="block text-sm break-words text-muted">{column}</span>
                  <span className="block font-medium text-pretty">{optionLabel(decision, current)}</span>
                  {value && current === chosen && <span className="mt-0.5 block text-sm text-pretty break-words text-soft">{value}</span>}
                </span>
                <span
                  className={`text-sm max-sm:order-last ${
                    current !== chosen ? 'text-fixed' : needsReview(decision) && !confirmed ? 'text-problem' : 'text-muted'
                  }`}
                >
                  {current !== chosen ? 'Changed by you' : decider(decision)}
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
                {options.length > 1 && !confirmed && (
                  <div className="mt-5">
                    <Choices
                      label="What should happen?"
                      value={current}
                      onChange={(option) => change(decision, option)}
                      options={options}
                    />
                  </div>
                )}
              </div>
            </details>
          )
        })}
      </div>

      <div role="status">
        {changed > 0 && !confirmed && (
          <div className="mt-5 flex flex-wrap items-center justify-between gap-x-8 gap-y-3 rounded-xl border border-fixed/40 px-5 py-4">
            <p className="max-w-[34rem] text-pretty">
              {plural(changed, 'change')}. {!review && 'With your own data, you can run again with this. '}The same rows
              stay in the training and test sets, so the comparison is fair.
            </p>
            <div className="flex flex-wrap items-center gap-6">
              {review && (
                <button
                  type="button"
                  onClick={() => {
                    review.onRun(changes)
                    setChanges({})
                  }}
                  className="silver-button cursor-pointer px-5 py-2.5"
                >
                  Run again
                </button>
              )}
              <button type="button" onClick={() => setChanges({})} className="cursor-pointer text-muted transition-colors hover:text-fg">
                Undo
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}
