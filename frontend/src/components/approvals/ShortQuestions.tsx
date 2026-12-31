import { useState } from 'react'
import type { FeatureIdea, MetricQuestion } from '../../lib/approvals'
import { metrics } from '../../lib/metrics'
import { CheckRow } from '../ui/CheckRow'

/** Asked only when AI has an idea for a new column. Answers with the accepted names. */
export function FeaturesStep({ ideas, onAnswer }: { ideas: FeatureIdea[]; onAnswer: (accepted: string[]) => void }) {
  const [accepted, setAccepted] = useState<string[]>([])
  return (
    <section>
      <h1 className="text-page">Add new columns?</h1>
      <p className="mt-3 max-w-[40rem] text-body text-pretty text-muted">
        AI thinks these could help the models. They are made from columns you already have. Tick the ones that make sense.
      </p>
      <div className="panel mt-8 px-6 py-3 sm:px-9">
        {ideas.map(({ name, how, reason }) => (
          <CheckRow
            key={name}
            label={name}
            detail={`${how}. ${reason}`}
            checked={accepted.includes(name)}
            onChange={(add) => setAccepted(add ? [...accepted, name] : accepted.filter((other) => other !== name))}
          />
        ))}
      </div>
      <button type="button" onClick={() => onAnswer(accepted)} className="silver-button mt-7 cursor-pointer px-8 py-3">
        {accepted.length === 0 ? 'Continue without them' : accepted.length === 1 ? 'Add 1 column' : `Add ${accepted.length} columns`}
      </button>
    </section>
  )
}

/** Asked only when another score fits clearly better than the one the user chose. */
export function MetricStep({ question, onAnswer }: { question: MetricQuestion; onAnswer: (answer: 'recommended' | 'keep') => void }) {
  const chosen = metrics[question.chosen]
  const recommended = metrics[question.recommended]
  return (
    <section>
      <h1 className="text-page">{recommended.name} fits your data better</h1>
      <p className="mt-3 max-w-[40rem] text-body text-pretty text-muted">
        You chose {chosen.name}. {question.reason}
      </p>
      <dl className="mt-8 grid gap-4 sm:grid-cols-2">
        {[
          { title: 'Recommended', ...recommended },
          { title: 'Your choice', ...chosen },
        ].map(({ title, name, meaning }) => (
          <div key={title} className="panel p-6">
            <dt>
              <span className="block text-sm text-muted">{title}</span>
              <span className="text-title font-medium">{name}</span>
            </dt>
            <dd className="mt-2 text-pretty text-soft">{meaning}</dd>
          </div>
        ))}
      </dl>
      <div className="mt-7 flex flex-wrap items-center gap-6">
        <button type="button" onClick={() => onAnswer('recommended')} className="silver-button cursor-pointer px-8 py-3">
          Use {recommended.name}
        </button>
        <button type="button" onClick={() => onAnswer('keep')} className="cursor-pointer text-muted transition-colors hover:text-fg">
          Keep {chosen.name}
        </button>
      </div>
    </section>
  )
}
