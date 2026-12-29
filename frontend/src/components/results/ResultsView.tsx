import type { Change, Results } from '../../lib/results'
import { Decisions } from './Decisions'
import { ModelRanking } from './ModelRanking'
import { ResultFiles } from './ResultFiles'

/** The whole result of one dataset. It only draws what it is given, so real results can use it too. */
export function ResultsView({ results }: { results: Results }) {
  const { file_name, rows, columns, blanks, train_rows, test_rows, ranking, files, decisions, warnings } = results
  return (
    <>
      <h1 className="text-page">Your data is ready</h1>
      <p className="mt-3 max-w-[44rem] text-body text-pretty text-muted">
        {file_name} is cleaned and split into {train_rows.toLocaleString('en-US')} rows for training and{' '}
        {test_rows.toLocaleString('en-US')} for testing.
      </p>

      <div className="mt-12 grid items-start gap-x-16 gap-y-14 lg:grid-cols-[minmax(0,1fr)_21rem]">
        <ModelRanking ranking={ranking} />
        <div className="lg:sticky lg:top-24 lg:row-span-2">
          <ResultFiles files={files} />
          <dl className="mt-8 grid gap-3 px-6">
            <Compare label="Rows" change={rows} />
            <Compare label="Columns" change={columns} />
            <Compare label="Blank values" change={blanks} />
          </dl>
        </div>
        <div className="grid gap-14">
          {warnings.length > 0 && (
            <section aria-labelledby="warnings-title">
              <h2 id="warnings-title" className="text-section">
                Good to know
              </h2>
              <ul className="mt-4 grid max-w-[44rem] list-disc gap-3 pl-5 text-pretty text-soft marker:text-problem">
                {warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            </section>
          )}
          <Decisions decisions={decisions} />
        </div>
      </div>
    </>
  )
}

function Compare({ label, change }: { label: string; change: Change }) {
  return (
    <div className="flex justify-between gap-6">
      <dt className="text-muted">{label}</dt>
      <dd>
        <span className="text-muted">{change.before.toLocaleString('en-US')}</span>
        <span aria-hidden="true" className="mx-2 text-muted">
          →
        </span>
        <span className="sr-only"> became </span>
        {change.after.toLocaleString('en-US')}
      </dd>
    </div>
  )
}
