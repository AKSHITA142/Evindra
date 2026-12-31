import { useState, type FormEvent } from 'react'
import type { Goal, GoalRequest } from '../../lib/approvals'
import { Choices } from '../ui/Choices'
import { SelectField } from '../ui/SelectField'

type Props = { request: GoalRequest; answer?: Goal; onApprove: (goal: Goal) => void }

/** Gate A: what to predict or find, before anything is changed. */
export function GoalStep({ request, answer, onApprove }: Props) {
  const { columns, suggested, source, note, detected, targets, warnings, unclear_dates } = request
  const [goal, setGoal] = useState<Goal>(answer ?? suggested)
  const [checked, setChecked] = useState(false)

  const change = (update: Partial<Goal>) => setGoal({ ...goal, ...update })
  const grouping = goal.task === 'clustering'
  const errors = {
    brief: goal.brief.trim() ? undefined : 'Write a few words about the goal.',
    target: grouping || goal.target ? undefined : 'Choose the column to predict.',
    dates: unclear_dates && !goal.first_in_dates ? 'Choose how to read these dates.' : undefined,
  }
  const problem = checked ? (errors.brief ?? errors.target ?? errors.dates) : undefined
  const reason = targets.find(({ column }) => column === goal.target)?.reason

  /** What the column holds decides the task, until the user picks another one. */
  function choose(target: string | null) {
    change({ target, task: (target && detected?.[target]) || goal.task })
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    setChecked(true)
    if (errors.brief || errors.target || errors.dates) return
    onApprove({ ...goal, brief: goal.brief.trim(), target: grouping ? null : goal.target })
  }

  return (
    <form onSubmit={submit} noValidate>
      <h1 className="text-page">Is this your goal?</h1>
      <p className="mt-3 max-w-[40rem] text-body text-pretty text-muted">
        {source === 'ai' ? 'AI suggested this from your answers and column names.' : 'This comes from your answers.'} Change
        anything that is wrong. Your data stays as it is until you approve.
      </p>
      {note && <p className="mt-4 max-w-[40rem] text-pretty text-problem">{note}</p>}

      <div className="panel mt-8 grid gap-9 p-6 sm:p-9">
        <div>
          <label htmlFor="goal-brief" className="font-medium">
            The goal
          </label>
          <textarea
            id="goal-brief"
            rows={5}
            maxLength={900}
            value={goal.brief}
            aria-invalid={checked && errors.brief ? true : undefined}
            onChange={(event) => change({ brief: event.target.value })}
            className="mt-3 block w-full rounded-[9px] border border-[#5c5f65] bg-ink/60 px-3.5 py-2.5 transition-colors outline-none hover:border-muted focus:border-fg aria-invalid:border-problem"
          />
        </div>

        <Choices
          label="What should Evindra do?"
          value={goal.task}
          onChange={(task) => change({ task })}
          options={[
            { value: 'classification', label: 'Predict a category' },
            { value: 'regression', label: 'Predict a number' },
            { value: 'clustering', label: 'Find groups' },
            { value: 'unknown', label: 'Not sure, check my data' },
          ]}
        />

        {!grouping && (
          <div>
            <SelectField
              label="Which column should it predict?"
              hint={reason}
              error={checked ? errors.target : undefined}
              value={goal.target === null ? '' : columns.indexOf(goal.target)}
              onChange={(event) => choose(event.target.value === '' ? null : columns[Number(event.target.value)])}
            >
              <option value="">Choose a column</option>
              {columns.map((column, index) => (
                <option key={column} value={index}>
                  {column}
                  {targets.some((target) => target.column === column) ? ' (suggested)' : ''}
                </option>
              ))}
            </SelectField>
            {goal.target === suggested.target && warnings.length > 0 && (
              <ul className="mt-4 grid gap-2 text-pretty text-problem">
                {warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {unclear_dates && (
          <Choices
            label={`What does ${unclear_dates.example} mean?`}
            hint={`${unclear_dates.count.toLocaleString('en-US')} dates in ${unclear_dates.column} can be read in two ways.`}
            error={checked ? errors.dates : undefined}
            value={goal.first_in_dates}
            onChange={(first_in_dates) => change({ first_in_dates })}
            options={[
              { value: 'day', label: unclear_dates.as_day },
              { value: 'month', label: unclear_dates.as_month },
            ]}
          />
        )}
      </div>

      <p role="alert" className="mt-5 text-problem empty:hidden">
        {problem}
      </p>
      <button type="submit" className="silver-button mt-7 cursor-pointer px-8 py-3">
        Approve goal
      </button>
    </form>
  )
}
