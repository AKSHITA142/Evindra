import type { Task } from '../../lib/approvals'
import { formatScore, lowerIsBetter, metrics } from '../../lib/metrics'
import type { Ranking } from '../../lib/results'

/** The models as bars, with the simple guess marked on every row. */
export function ModelRanking({ ranking, task }: { ranking: Ranking; task: Task }) {
  const { metric, models, baseline, beats_baseline, test_score, test_baseline } = ranking
  const [best] = models
  const { name: metricName, meaning } = metrics[metric]
  const lower = lowerIsBetter(metric)
  const grouping = task === 'clustering'
  const guess = grouping ? 'Shuffled data' : 'A simple guess'
  const format = (score: number) => formatScore(metric, score)

  // Most scores go from 0 to 1. Errors have no limit, and a few scores can be below 0.
  const scores = [baseline ?? 0, ...models.map(({ score }) => score)]
  const start = Math.min(0, ...scores)
  const end = Math.max(lower ? 0 : 1, ...scores) * (lower ? 1.05 : 1) || 1
  const place = (score: number) => ((score - start) / (end - start)) * 100

  const title = !beats_baseline
    ? grouping
      ? 'No clear groups were found'
      : 'No model beats a simple guess yet'
    : grouping
      ? `${best.name} finds the clearest groups`
      : `${best.name} suits your data best`

  return (
    <section aria-labelledby="ranking-title">
      <h2 id="ranking-title" className="text-section">
        {title}
      </h2>
      <p className="mt-2 max-w-[40rem] text-pretty text-soft">
        {!beats_baseline && `${best.name} came first, but it is not recommended. `}
        {test_score !== null && (
          <>
            {metricName} is <strong className="font-medium text-fg">{format(test_score)}</strong> on the test set, which no
            model had seen before.
            {test_baseline !== null && ` ${guess} gets ${format(test_baseline)}.`}
          </>
        )}{' '}
        {lower ? 'Lower is better.' : 'Higher is better, and 1 is the best.'}
      </p>

      <ol className="mt-8 grid gap-5">
        {models.map(({ name, score, spread, fit_seconds }, index) => (
          <li key={name} className="grid grid-cols-[1fr_auto] items-center gap-x-5 gap-y-1.5 sm:grid-cols-[11rem_1fr_13.5rem]">
            <span className={index === 0 ? 'font-medium' : 'text-soft'}>
              {index + 1}. {name}
            </span>
            <span aria-hidden="true" className="relative h-4 max-sm:order-last max-sm:col-span-2">
              <span className="absolute inset-y-0 left-0 w-full rounded-r-sm bg-white/5" />
              <span
                className={`absolute inset-y-0 rounded-r-sm ${index === 0 ? 'bg-fg' : 'bg-[#80848c]'}`}
                style={{ left: `${place(Math.min(0, score))}%`, width: `${Math.abs(place(score) - place(0))}%` }}
              />
              {baseline !== null && (
                <span className="absolute -inset-y-1.5 w-0.5 bg-ink" style={{ left: `${place(baseline)}%` }}>
                  <span className="absolute inset-y-0 left-0 border-l-2 border-dotted border-problem" />
                </span>
              )}
            </span>
            <span className="text-right whitespace-nowrap">
              <span className={index === 0 ? 'font-medium' : ''}>{format(score)}</span>
              <span className="text-sm text-muted">
                {' '}
                ± {format(spread)}, {fit_seconds < 0.1 ? 'under 0.1' : fit_seconds} s
              </span>
            </span>
          </li>
        ))}
      </ol>

      {baseline !== null && (
        <p className="mt-6 flex items-center gap-3 text-sm text-soft">
          <span aria-hidden="true" className="h-5 border-l-2 border-dotted border-problem" />
          {guess}, {format(baseline)}
        </p>
      )}
      <p className="mt-2 max-w-[40rem] text-sm text-pretty text-muted">
        These scores come from the training set only. Each row shows the score, how much it varies, and the training
        time. The score is {metricName}. {meaning}
      </p>
    </section>
  )
}
