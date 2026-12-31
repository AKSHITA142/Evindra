import { useState, type FormEvent, type ReactNode } from 'react'
import { planProblem, recommendedMetric, type Plan, type PlanRequest } from '../../lib/approvals'
import { plural } from '../../lib/jobs'
import { metrics, needsPositive, type Metric } from '../../lib/metrics'
import { CheckRow } from '../ui/CheckRow'
import { Choices } from '../ui/Choices'
import { ModelFamily } from '../ui/ModelFamily'
import { SelectField } from '../ui/SelectField'
import { TestSize } from '../ui/TestSize'
import { ColumnList } from './ColumnList'

type Props = { request: PlanRequest; answer?: Plan; onApprove: (plan: Plan) => void; onBack: () => void }

/** The suggestions that the user accepts column by column. */
type ListName = 'merge_spellings' | 'blank_impossible' | 'use_rules'

/** Gate B: how the data is read, fixed and split. */
export function PlanStep({ request, answer, onApprove, onBack }: Props) {
  const { goal, rows, columns, notes = [], split_notes = [], spellings, impossible, rules, repeated_rows, labels } = request
  const [plan, setPlan] = useState<Plan>(answer ?? request.suggested)
  const [checked, setChecked] = useState(false)

  const change = (update: Partial<Plan>) => setPlan({ ...plan, ...update })
  const recommended = recommendedMetric(request, plan.worse_mistake)
  const problem = checked ? planProblem(plan, request) : null
  const grouping = goal.task === 'clustering'
  const testRows = Math.round(rows * plan.test_size)

  function accept(list: ListName, column: string, accepted: boolean) {
    change({ [list]: accepted ? [...plan[list], column] : plan[list].filter((other) => other !== column) })
  }

  function changeMistake(worse_mistake: Plan['worse_mistake']) {
    // The score follows this answer, unless the user picked another score.
    const follows = plan.metric === recommended.metric
    change({ worse_mistake, metric: follows ? recommendedMetric(request, worse_mistake).metric : plan.metric })
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    setChecked(true)
    if (!planProblem(plan, request)) onApprove(plan)
  }

  /** Fixes for a column that is left out would do nothing. */
  const isUsed = ({ column }: { column: string }) => !plan.exclude.includes(column)
  const fixes = [
    ...spellings.filter(isUsed).map(({ column, changes }) => (
      <CheckRow
        key={`spelling-${column}`}
        label={`Merge spellings in ${column}`}
        detail={changes.map(({ from, to }) => `${from} → ${to}`).join(', ')}
        checked={plan.merge_spellings.includes(column)}
        onChange={(accepted) => accept('merge_spellings', column, accepted)}
      />
    )),
    ...impossible.filter(isUsed).map(({ column, limit, count }) => (
      <CheckRow
        key={`impossible-${column}`}
        label={`Make ${plural(count, 'impossible value')} in ${column} blank`}
        detail={limit}
        checked={plan.blank_impossible.includes(column)}
        onChange={(accepted) => accept('blank_impossible', column, accepted)}
      />
    )),
    ...rules.filter(isUsed).map(({ column, limit, count }) => (
      <CheckRow
        key={`rule-${column}`}
        label={`Limit ${column}`}
        detail={`AI suggests this limit: ${limit} This makes ${plural(count, 'value')} blank.`}
        checked={plan.use_rules.includes(column)}
        onChange={(accepted) => accept('use_rules', column, accepted)}
      />
    )),
  ]
  if (repeated_rows > 0) {
    fixes.push(
      <CheckRow
        key="repeats"
        label={plan.key ? 'Remove repeated rows' : `Remove ${plural(repeated_rows, 'repeated row')}`}
        detail={`They match another row in everything except IDs. Keep them if they are different people or events.${
          plan.key ? ` Because you split by ${plan.key}, only rows that share its value are removed.` : ''
        }`}
        checked={plan.drop_repeats}
        onChange={(drop_repeats) => change({ drop_repeats })}
      />,
    )
  }

  return (
    <form onSubmit={submit} noValidate>
      <h1 className="text-page">Check the plan for your data</h1>
      <p className="mt-3 max-w-[40rem] text-body text-pretty text-muted">
        Everything below is a suggestion. You can change it before the data is cleaned and split.
      </p>
      <p className="mt-3 max-w-[40rem] text-pretty text-soft">
        <span className="text-muted">The goal:</span> {goal.brief}
      </p>

      <div className="panel mt-8 grid px-6 sm:px-9">
        {notes.length > 0 && (
          <Section title="Good to know">
            <NoteList notes={notes} />
          </Section>
        )}

        <Section title="Columns" about="Untick a column to leave it out. Leave out anything you would not know yet when you make a prediction. Open a column to change how it is read.">
          <MissedColumns columns={columns} plan={plan} onKeep={(name) => change({ exclude: plan.exclude.filter((other) => other !== name) })} />
          <ColumnList columns={columns} plan={plan} onChange={change} />
        </Section>

        {fixes.length > 0 && (
          <Section title="Fixes" about="Only the ticked fixes are made.">
            <div>{fixes}</div>
          </Section>
        )}

        <Section title="Training and test sets" about="The test set stays locked away until the final check.">
          <div className="grid gap-8">
            <Choices
              label="How should the rows be split?"
              value={plan.strategy}
              onChange={(strategy) => change({ strategy, key: null })}
              options={[
                ...(goal.task === 'classification' ? [{ value: 'stratified' as const, label: 'Balanced' }] : []),
                { value: 'random', label: 'Random' },
                { value: 'time', label: 'By time' },
                { value: 'group', label: 'By group' },
              ]}
            />
            {split_notes.length > 0 && <NoteList notes={split_notes} />}
            {(plan.strategy === 'time' || plan.strategy === 'group') && (
              <SelectField
                label={plan.strategy === 'time' ? 'Which column holds the date?' : 'Which column holds the group?'}
                hint={plan.strategy === 'time' ? 'The newest rows go to the test set.' : 'Each group stays together on one side.'}
                error={checked && !plan.key ? 'Choose a column.' : undefined}
                value={plan.key === null ? '' : columns.findIndex(({ name }) => name === plan.key)}
                onChange={(event) => change({ key: event.target.value === '' ? null : columns[Number(event.target.value)].name })}
              >
                <option value="">Choose a column</option>
                {columns.map(({ name }, index) => (
                  <option key={name} value={index}>
                    {name}
                  </option>
                ))}
              </SelectField>
            )}
            <div>
              <TestSize value={plan.test_size} onChange={(test_size) => change({ test_size })} />
              <p className="mt-1.5 text-sm text-muted">
                About {(rows - testRows).toLocaleString('en-US')} rows for training and {testRows.toLocaleString('en-US')} for testing
              </p>
            </div>
          </div>
        </Section>

        <Section title="How models are compared">
          <div className="grid gap-8">
            {labels.length === 2 && (
              <Choices
                label="Which mistake is worse?"
                value={plan.worse_mistake}
                onChange={changeMistake}
                options={[
                  { value: 'none', label: 'No preference' },
                  { value: 'missed_positive', label: 'A miss' },
                  { value: 'false_alarm', label: 'A false alarm' },
                ]}
              />
            )}
            <SelectField
              label="Which score should rank the models?"
              hint={metrics[plan.metric].meaning}
              value={plan.metric}
              onChange={(event) => change({ metric: event.target.value as Metric })}
            >
              {request.metrics.map((metric) => (
                <option key={metric} value={metric}>
                  {metrics[metric].name}
                  {metric === recommended.metric ? ' (recommended)' : ''}
                </option>
              ))}
            </SelectField>
            <p className="-mt-4 text-pretty text-soft">
              {recommended.source === 'ai' ? 'AI recommends' : 'We recommend'} {metrics[recommended.metric].name}. {recommended.reason}
            </p>
            {needsPositive(plan.metric) && labels.length === 2 && (
              <Choices
                label={`Which answer in ${goal.target} do you want to find?`}
                value={plan.positive_label}
                onChange={(positive_label) => change({ positive_label })}
                options={labels.map((label) => ({ value: label, label }))}
              />
            )}
            {!grouping && (
              <ModelFamily value={plan.model_family} onChange={(model_family) => change({ model_family })} />
            )}
          </div>
        </Section>
      </div>

      <p role="alert" className="mt-5 text-problem empty:hidden">
        {problem}
      </p>
      <div className="mt-7 flex flex-wrap items-center gap-6">
        <button type="submit" className="silver-button cursor-pointer px-8 py-3">
          Approve plan
        </button>
        <button type="button" onClick={onBack} className="cursor-pointer text-muted transition-colors hover:text-fg">
          Back to the goal
        </button>
      </div>
    </form>
  )
}

/** Useful columns that the user left out. The user decides. */
function MissedColumns({ columns, plan, onKeep }: { columns: PlanRequest['columns']; plan: Plan; onKeep: (name: string) => void }) {
  const missed = columns.filter(({ name, missed }) => missed && plan.exclude.includes(name) && name !== plan.key)
  return (
    <div role="status">
      {missed.length > 0 && (
        <ul className="mb-5 rounded-xl border border-problem/50 px-5">
          {missed.map(({ name, missed }) => (
            <li key={name} className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-line py-4 not-last:border-b">
              <div className="min-w-0 flex-1 basis-64">
                <p className="font-medium break-words text-problem">You left out {name}, but it looks useful</p>
                <p className="mt-0.5 text-sm text-pretty text-soft">
                  {missed} Leave it out only if you won’t know it when you make a prediction.
                </p>
              </div>
              <button type="button" onClick={() => onKeep(name)} className="silver-button cursor-pointer px-5 py-2">
                Use {name.length > 24 ? 'this column' : name}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function NoteList({ notes }: { notes: string[] }) {
  return (
    <ul className="grid max-w-[40rem] list-disc gap-2 pl-5 text-pretty text-soft marker:text-muted">
      {notes.map((note) => (
        <li key={note}>{note}</li>
      ))}
    </ul>
  )
}

function Section({ title, about, children }: { title: string; about?: string; children: ReactNode }) {
  return (
    <section className="min-w-0 border-line py-8 not-last:border-b sm:py-9">
      <h2 className="text-section">{title}</h2>
      {about && <p className="mt-1 max-w-[40rem] text-pretty text-muted">{about}</p>}
      <div className="mt-5">{children}</div>
    </section>
  )
}
