import { needsReview, type Change, type Results, type Review } from '../../lib/results'
import { Decisions } from './Decisions'
import { ModelRanking } from './ModelRanking'
import { ImproveFurther } from './ImproveFurther'
import { FileGuide } from './FileGuide'
import { GroupSizes } from './GroupSizes'
import { ResultFiles } from './ResultFiles'
import { ReviewPanel } from './ReviewPanel'

/** The whole result of one dataset. It only draws what it is given, so the samples use it too. */
export function ResultsView({ results, review, fileUrl }: { results: Results; review?: Review; fileUrl?: (name: string) => string }) {
  const { file_name, rows, columns, blanks, train_rows, test_rows, ranking, files, decisions, warnings, errors } = results
  return (
    <>
      <h1 className="text-page">Your data is ready</h1>
      <p className="mt-3 max-w-[44rem] text-body text-pretty text-muted">
        {file_name} is cleaned and split into {train_rows.toLocaleString('en-US')} rows for training and{' '}
        {test_rows.toLocaleString('en-US')} for testing.
      </p>

      {review && <ReviewPanel review={review} toReview={decisions.filter(needsReview).length} />}

      <div className="mt-12 grid items-start gap-x-16 gap-y-14 lg:grid-cols-[minmax(0,1fr)_21rem]">
        <div className="grid gap-14">
          <ModelRanking ranking={ranking} task={results.task} />
          {results.group_sizes && <GroupSizes sizes={results.group_sizes} />}
        </div>
        <div className="lg:sticky lg:top-24 lg:row-span-2">
          <ResultFiles
            files={files}
            bestKind={results.best_kind}
            bestModel={ranking.models[0].name}
            fileUrl={fileUrl}
            note={review ? 'You can download them after you confirm the results.' : 'With your own data, you can download each file here.'}
          />
          <dl className="mt-8 grid gap-3 px-6">
            <Compare label="Rows" change={rows} />
            <Compare label="Columns" change={columns} />
            <Compare label="Blank values" change={blanks} />
          </dl>
        </div>
        <div className="grid gap-14">
          <FileGuide results={results} />
          <Notes title="Good to know" notes={warnings} />
          <Notes title="Where it goes wrong" notes={errors} />
          {results.improve && <ImproveFurther improve={results.improve} />}
          <Decisions decisions={decisions} review={review} />
        </div>
      </div>
    </>
  )
}

function Notes({ title, notes }: { title: string; notes: string[] }) {
  if (notes.length === 0) return null
  return (
    <section>
      <h2 className="text-section">{title}</h2>
      <ul className="mt-4 grid max-w-[44rem] list-disc gap-3 pl-5 text-pretty text-soft marker:text-problem">
        {notes.map((note) => (
          <li key={note}>{note}</li>
        ))}
      </ul>
    </section>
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
