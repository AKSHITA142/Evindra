import { plural } from '../../lib/jobs'
import type { Review } from '../../lib/results'

/** Asks the user to confirm the results, and lists what they changed. */
export function ReviewPanel({ review, toReview }: { review: Review; toReview: number }) {
  const { confirmed, rounds, can_undo, onUndo, onConfirm } = review
  return (
    <section aria-labelledby="review-title" className="panel panel-lit mt-9 p-6 sm:p-8">
      <div className="flex flex-wrap items-center justify-between gap-x-10 gap-y-5">
        <div role="status" className="max-w-[38rem]">
          <h2 id="review-title" className="text-title">
            {confirmed ? 'You confirmed these results' : 'Do these results look right?'}
          </h2>
          <p className="mt-1.5 text-pretty text-soft">
            {confirmed
              ? 'The report says that you checked them.'
              : `${toReview > 0 ? `${plural(toReview, 'decision')} had no fixed rule, so please check ${toReview === 1 ? 'it' : 'them'}. ` : ''}You can change a decision below and run again, or confirm.`}
          </p>
        </div>
        {!confirmed && (
          <div className="flex flex-wrap items-center gap-6">
            <button type="button" onClick={onConfirm} className="silver-button cursor-pointer px-6 py-3">
              Confirm results
            </button>
            {toReview > 0 && (
              <a href="#decisions-title" className="border-b border-muted transition-colors hover:border-fg">
                Check decisions
              </a>
            )}
          </div>
        )}
      </div>
      {rounds.length > 0 && (
        <div className="mt-6 border-t border-line pt-5">
          <h3 className="font-medium">What you changed</h3>
          <ol className="mt-3 grid gap-4">
            {rounds.map(({ changes, effect }, index) => (
              <li key={index}>
                {changes.map(({ column, before, after }) => (
                  <p key={column + before} className="text-pretty break-words text-soft">
                    <span className="text-fg">{column}:</span> {before} → {after}
                  </p>
                ))}
                <p className="text-sm text-pretty text-muted">{effect}</p>
              </li>
            ))}
          </ol>
          {!confirmed && can_undo && (
            <button type="button" onClick={onUndo} className="mt-4 cursor-pointer text-muted transition-colors hover:text-fg">
              Undo the last run
            </button>
          )}
        </div>
      )}
    </section>
  )
}
