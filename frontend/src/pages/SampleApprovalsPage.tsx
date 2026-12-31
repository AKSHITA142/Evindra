import { useState } from 'react'
import { Link, Navigate, useNavigate, useParams } from 'react-router'
import { GoalStep } from '../components/approvals/GoalStep'
import { PlanStep } from '../components/approvals/PlanStep'
import { FeaturesStep, MetricStep } from '../components/approvals/ShortQuestions'
import { Footer } from '../components/layout/Footer'
import { Navbar } from '../components/layout/Navbar'
import { ResultsView } from '../components/results/ResultsView'
import { SampleNote } from '../components/results/SampleNote'
import { sampleGoal, sampleIdeas, sampleMetricQuestion, samplePlan } from '../data/sampleApprovals'
import { loanResults } from '../data/sampleResults'
import { usePageTitle } from '../hooks/usePageTitle'
import type { Goal, Plan } from '../lib/approvals'
import type { Results, ReviewRound } from '../lib/results'

const steps = { goal: 'Goal', plan: 'Data plan', columns: 'New columns', score: 'Better score', results: 'Results' }
type Step = keyof typeof steps

/** A walk through every question of the pipeline, with made-up data. Nothing is saved or sent. */
export function SampleApprovalsPage() {
  usePageTitle('Sample questions')
  const navigate = useNavigate()
  const { step = 'goal' } = useParams()
  const [goal, setGoal] = useState<Goal>()
  const [plan, setPlan] = useState<Plan>()

  if (!(step in steps)) return <Navigate to="/sample-approvals" replace />
  const go = (next: Step) => void navigate(`/sample-approvals/${next}`)

  return (
    <>
      <Navbar />
      <main className="page pt-8 pb-28">
        <SampleNote>
          Try the questions Evindra asks while it prepares a file. Nothing is saved. “New columns” and “Better score” are
          only asked when they are needed.
        </SampleNote>
        <nav aria-label="Steps" className="mb-10">
          <ol className="flex flex-wrap gap-x-7 gap-y-2">
            {Object.entries(steps).map(([key, label], index) => (
              <li key={key}>
                <Link
                  to={`/sample-approvals/${key}`}
                  aria-current={key === step ? 'step' : undefined}
                  className="border-b border-transparent pb-1 text-muted transition-colors hover:text-fg aria-[current]:border-fg aria-[current]:text-fg"
                >
                  {index + 1}. {label}
                </Link>
              </li>
            ))}
          </ol>
        </nav>

        {step === 'results' ? (
          <SampleReview />
        ) : (
          <div className="max-w-[820px]">
            {step === 'goal' && (
              <GoalStep
                request={sampleGoal}
                answer={goal}
                onApprove={(approved) => {
                  setGoal(approved)
                  setPlan(undefined) // the plan depends on the goal
                  go('plan')
                }}
              />
            )}
            {step === 'plan' && (
              <PlanStep
                request={samplePlan(goal ?? sampleGoal.suggested)}
                answer={plan}
                onApprove={(approved) => {
                  setPlan(approved)
                  go('columns')
                }}
                onBack={() => go('goal')}
              />
            )}
            {step === 'columns' && <FeaturesStep ideas={sampleIdeas} onAnswer={() => go('score')} />}
            {step === 'score' && <MetricStep question={sampleMetricQuestion} onAnswer={() => go('results')} />}
          </div>
        )}
      </main>
      <Footer />
    </>
  )
}

/** The results with a working review. Running again only changes the decisions, because the scores are made up. */
function SampleReview() {
  const [versions, setVersions] = useState<Results[]>([loanResults])
  const [rounds, setRounds] = useState<ReviewRound[]>([])
  const [confirmed, setConfirmed] = useState(false)
  const results = versions[versions.length - 1]

  function run(choices: Record<string, string>) {
    const changed = results.decisions.filter(({ id }) => id in choices)
    const decisions = results.decisions.map((decision) => {
      if (!(decision.id in choices)) return decision
      const chosen = choices[decision.id]
      const alternatives = [decision.chosen, ...decision.alternatives].filter((option) => option !== chosen)
      return { ...decision, chosen, alternatives, reason: 'You chose this after seeing the results.', decided_by: 'user' as const }
    })
    setVersions([...versions, { ...results, decisions }])
    setRounds([
      ...rounds,
      {
        changes: changed.map(({ id, column, chosen }) => ({ column, before: chosen, after: choices[id] })),
        effect: 'In this sample the scores stay the same. With your data, you see the score before and after.',
      },
    ])
    window.scrollTo({ top: 0 })
  }

  function undo() {
    setVersions(versions.slice(0, -1))
    setRounds(rounds.slice(0, -1))
  }

  return (
    <ResultsView
      results={results}
      review={{ confirmed, rounds, onRun: run, onUndo: undo, onConfirm: () => setConfirmed(true) }}
    />
  )
}
