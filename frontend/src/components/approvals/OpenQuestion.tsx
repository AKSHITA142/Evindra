import { useEffect, useState } from 'react'
import { useLoad } from '../../hooks/useLoad'
import type { ApiError } from '../../lib/api'
import type { Question } from '../../lib/approvals'
import { answerQuestion, getQuestion, type Job } from '../../lib/jobs'
import { ResultsView } from '../results/ResultsView'
import { GoalStep } from './GoalStep'
import { PlanStep } from './PlanStep'
import { FeaturesStep, MetricStep } from './ShortQuestions'

type Props = { job: Job; onUpdate: (job: Job) => void }

/** Shows what the pipeline is waiting for, and sends the answer. */
export function OpenQuestion({ job, onUpdate }: Props) {
  const { data: question, error: loadError } = useLoad(getQuestion, job.id)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    window.scrollTo({ top: 0 })
  }, [])

  if (!question) return <Loading error={loadError} />

  async function send(answer: object) {
    setBusy(true)
    setError('')
    try {
      onUpdate(await answerQuestion(job.id, question!.id, answer))
      window.scrollTo({ top: 0 })
    } catch (failure) {
      const { status, message } = failure as ApiError
      if (status === 409) return window.location.reload() // answered in another tab, so show what came of it
      setError(message)
      setBusy(false)
    }
  }

  return (
    <>
      {question.error && (
        <p role="alert" className="mb-8 max-w-[820px] rounded-xl border border-problem/50 px-5 py-4 text-pretty text-problem">
          {question.error}
        </p>
      )}
      {/* Turns off every button and field while the answer is being sent. */}
      <fieldset disabled={busy} className={`min-w-0 ${busy ? 'opacity-70' : ''}`}>
        <Step question={question} onAnswer={(answer) => void send(answer)} />
      </fieldset>
      <p role="alert" className="mt-5 text-problem empty:hidden">
        {error}
      </p>
    </>
  )
}

function Step({ question: { kind, data }, onAnswer }: { question: Question; onAnswer: (answer: object) => void }) {
  if (kind === 'review') {
    return (
      <ResultsView
        results={data.results}
        review={{
          confirmed: false,
          rounds: data.rounds,
          can_undo: data.can_undo,
          onRun: (choices) => onAnswer({ action: 'run', choices }),
          onUndo: () => onAnswer({ action: 'undo' }),
          onConfirm: () => onAnswer({ action: 'confirm' }),
        }}
      />
    )
  }
  return (
    <div className="max-w-[820px]">
      {kind === 'goal' && <GoalStep request={data} onApprove={onAnswer} />}
      {kind === 'plan' && <PlanStep request={data} onApprove={onAnswer} onBack={() => onAnswer({ back: true })} />}
      {kind === 'columns' && <FeaturesStep ideas={data.ideas} onAnswer={(accepted) => onAnswer({ accepted })} />}
      {kind === 'score' && <MetricStep question={data} onAnswer={(use) => onAnswer({ use })} />}
    </div>
  )
}

export function Loading({ error }: { error: string }) {
  return error ? (
    <p role="alert" className="text-problem">
      {error}
    </p>
  ) : (
    <p role="status" className="text-muted">
      Loading…
    </p>
  )
}
