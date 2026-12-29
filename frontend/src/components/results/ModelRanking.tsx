import type { Ranking } from '../../lib/results'

const percent = (score: number) => `${score * 100}%`

/** Scores from 0 to 1 as bars, with the simple guess marked on every row. */
export function ModelRanking({ ranking }: { ranking: Ranking }) {
  const [best] = ranking.models
  return (
    <section aria-labelledby="ranking-title">
      <h2 id="ranking-title" className="text-section">
        {best.name} suits your data best
      </h2>
      <p className="mt-2 max-w-[40rem] text-pretty text-soft">
        It scored <strong className="font-medium text-fg">{ranking.test_score.toFixed(2)}</strong> out of 1 on the
        test set, which no model had seen before. A simple guess scores {ranking.baseline.toFixed(2)}.
      </p>

      <ol className="mt-8 grid gap-5">
        {ranking.models.map(({ name, score, spread, fit_seconds }, index) => (
          <li key={name} className="grid grid-cols-[1fr_auto] items-center gap-x-5 gap-y-1.5 sm:grid-cols-[11rem_1fr_9.5rem]">
            <span className={index === 0 ? 'font-medium' : 'text-soft'}>
              {index + 1}. {name}
            </span>
            <span aria-hidden="true" className="relative h-4 max-sm:order-last max-sm:col-span-2">
              <span className="absolute inset-y-0 left-0 w-full rounded-r-sm bg-white/5" />
              <span
                className={`absolute inset-y-0 left-0 rounded-r-sm ${index === 0 ? 'bg-fg' : 'bg-[#80848c]'}`}
                style={{ width: percent(score) }}
              />
              <span className="absolute -inset-y-1.5 w-0.5 bg-ink" style={{ left: percent(ranking.baseline) }}>
                <span className="absolute inset-y-0 left-0 border-l-2 border-dotted border-problem" />
              </span>
            </span>
            <span className="text-right">
              <span className={index === 0 ? 'font-medium' : ''}>{score.toFixed(2)}</span>
              <span className="text-sm text-muted">
                {' '}
                ± {spread.toFixed(2)}, {fit_seconds} s
              </span>
            </span>
          </li>
        ))}
      </ol>

      <p className="mt-6 flex items-center gap-3 text-sm text-soft">
        <span aria-hidden="true" className="h-5 border-l-2 border-dotted border-problem" />
        Simple guess, {ranking.baseline.toFixed(2)}
      </p>
      <p className="mt-2 max-w-[40rem] text-sm text-pretty text-muted">
        These scores come from the training set only. Each row shows the score, how much it varies, and the training
        time. The score is {ranking.metric}. {ranking.metric_meaning}
      </p>
    </section>
  )
}
