import { useState, type FormEvent } from 'react'
import { flushSync } from 'react-dom'
import { Link, useNavigate } from 'react-router'
import type { ApiError } from '../../lib/api'
import { saveIntake, startJob, type Intake, type Job, type Preview } from '../../lib/jobs'
import { Choices } from '../ui/Choices'
import { SelectField } from '../ui/SelectField'
import { ColumnPicker } from './ColumnPicker'
import { DataPreview } from './DataPreview'

type Errors = Partial<Record<keyof Intake | 'form', string>>

const startingAnswers: Intake = {
  learning: 'supervised',
  target: null,
  problem_type: null,
  description: '',
  remove_columns: [],
  split_strategy: 'auto',
  test_size: 0.2,
  time_column: null,
  group_column: null,
  model_family: 'unsure',
  worse_mistake: 'none',
  time_limit_minutes: 10,
  use_ai: true,
}

/** The two target choices that aren't columns. Columns use their position, so no name can clash. */
const NOT_CHOSEN = ''
const SUGGEST = 'suggest'

type Props = { job: Job; preview?: Preview }

export function AnswersForm({ job, preview }: Props) {
  const navigate = useNavigate()
  const [answers, setAnswers] = useState<Intake>(job.intake ?? startingAnswers)
  const [targetChosen, setTargetChosen] = useState(job.intake !== null)
  const [errors, setErrors] = useState<Errors>({})
  const [busy, setBusy] = useState(false)

  const predicting = answers.learning === 'supervised'
  const balanceable = answers.learning !== 'unsupervised' && answers.problem_type !== 'regression'

  function change(update: Partial<Intake>) {
    const next = { ...answers, ...update }
    // An answer that no longer fits goes back to its default.
    if (next.learning === 'unsupervised' || (next.learning === 'supervised' && next.problem_type === 'regression')) {
      next.worse_mistake = 'none'
      if (next.split_strategy === 'stratified') next.split_strategy = 'auto'
    }
    next.remove_columns = next.remove_columns.filter((column) => column !== next.target)
    setAnswers(next)
    setErrors({})
  }

  function changeTarget(value: string) {
    setTargetChosen(value !== NOT_CHOSEN)
    change({ target: value === NOT_CHOSEN || value === SUGGEST ? null : job.columns[Number(value)] })
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    const found: Errors = {}
    if (predicting && !targetChosen) found.target = 'Choose a column, or let AI suggest one.'
    if (predicting && targetChosen && !answers.target && !answers.use_ai) {
      found.target = 'Choose a column. AI is switched off, so it can’t suggest one.'
    }
    if (answers.split_strategy === 'time' && !answers.time_column) found.time_column = 'Choose the date or time column.'
    if (answers.split_strategy === 'group' && !answers.group_column) found.group_column = 'Choose the group column.'
    if (Object.keys(found).length) return showErrors(found)

    setBusy(true)
    try {
      await saveIntake(job.id, { ...answers, target: predicting ? answers.target : null })
      await startJob(job.id)
      navigate(`/dashboard/jobs/${job.id}`, { replace: true })
    } catch (failure) {
      const { field, message } = failure as ApiError
      showErrors({ [field ?? 'form']: message })
      setBusy(false)
    }
  }

  function showErrors(found: Errors) {
    flushSync(() => setErrors(found)) // draws the messages now, so the first one can be focused
    const invalid = document.querySelector<HTMLElement>('[aria-invalid="true"]')
    invalid?.closest('details')?.setAttribute('open', '') // it may be under More options
    invalid?.focus()
  }

  const columnOptions = job.columns.map((column, index) => (
    <option key={column} value={index}>
      {column}
    </option>
  ))
  const selected = (column: string | null) => (column === null ? NOT_CHOSEN : job.columns.indexOf(column))
  const picked = (value: string) => (value === NOT_CHOSEN ? null : job.columns[Number(value)])

  return (
    <form onSubmit={submit} noValidate className="mt-8">
      {preview && (
        <DataPreview preview={preview} target={predicting ? answers.target : null} removed={answers.remove_columns} />
      )}

      <div className="panel mt-8 grid gap-9 p-6 sm:p-9">
        <Choices
          label="What do you want to do?"
          value={answers.learning}
          onChange={(learning) => change({ learning })}
          options={[
            { value: 'supervised', label: 'Predict something', detail: 'Such as whether a loan will be repaid' },
            { value: 'unsupervised', label: 'Find groups', detail: 'Such as similar kinds of customers' },
            { value: 'unknown', label: 'Not sure', detail: 'Evindra will suggest what fits' },
          ]}
        />

        {predicting && (
          <>
            <SelectField
              label="Which column do you want to predict?"
              error={errors.target}
              value={answers.target === null && targetChosen ? SUGGEST : selected(answers.target)}
              onChange={(event) => changeTarget(event.target.value)}
            >
              <option value={NOT_CHOSEN}>Choose a column</option>
              <option value={SUGGEST}>I don't know, suggest one</option>
              {columnOptions}
            </SelectField>
            <Choices
              label="What does that column hold?"
              value={answers.problem_type}
              onChange={(problem_type) => change({ problem_type })}
              options={[
                { value: 'classification', label: 'A category', detail: 'Yes or no, low or high' },
                { value: 'regression', label: 'A number', detail: 'A price, an age, a count' },
                { value: null, label: 'Not sure', detail: 'Evindra will check' },
              ]}
            />
          </>
        )}

        <div>
          <label htmlFor="description" className="font-medium">
            What is this data about? <span className="font-normal text-muted">Optional</span>
          </label>
          <p id="description-hint" className="mt-0.5 text-[0.9375rem] text-pretty text-muted">
            Say what each row is, what you need it for, and any units or oddities.
            {answers.use_ai && ' AI reads this, so leave out names and other personal details.'}
          </p>
          <textarea
            id="description"
            aria-describedby="description-hint"
            rows={4}
            maxLength={4000}
            value={answers.description}
            onChange={(event) => change({ description: event.target.value })}
            className="mt-3 block w-full rounded-[9px] border border-[#5c5f65] bg-ink/60 px-3.5 py-2.5 transition-colors outline-none hover:border-muted focus:border-fg"
          />
        </div>

        <ColumnPicker
          columns={job.columns.filter((column) => !predicting || column !== answers.target)}
          picked={answers.remove_columns}
          error={errors.remove_columns}
          onChange={(remove_columns) => change({ remove_columns })}
        />

        <details className="group border-t border-line pt-6">
          <summary className="flex cursor-pointer list-none items-center justify-between gap-6 [&::-webkit-details-marker]:hidden">
            <span>
              <span className="block font-medium">More options</span>
              <span className="text-[0.9375rem] text-muted">You can skip these. The defaults suit most data.</span>
            </span>
            <svg
              viewBox="0 0 20 20"
              aria-hidden="true"
              className="size-5 shrink-0 fill-none stroke-muted stroke-[1.5] transition-transform group-open:rotate-180"
            >
              <path d="m5 8 5 5 5-5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </summary>

          <div className="mt-8 grid gap-9">
            {balanceable && (
              <Choices
                label="Which mistake is worse?"
                hint="For illness, a miss is worse. For spam, a false alarm is worse."
                value={answers.worse_mistake}
                onChange={(worse_mistake) => change({ worse_mistake })}
                options={[
                  { value: 'none', label: 'No preference' },
                  { value: 'missed_positive', label: 'A miss' },
                  { value: 'false_alarm', label: 'A false alarm' },
                ]}
              />
            )}
            <Choices
              label="How should the data be split?"
              hint="Choose time to predict the future from the past, or group if the same person appears in many rows."
              value={answers.split_strategy}
              error={errors.split_strategy}
              onChange={(split_strategy) => change({ split_strategy })}
              options={[
                { value: 'auto', label: 'Automatic' },
                { value: 'random', label: 'Random' },
                ...(balanceable ? [{ value: 'stratified' as const, label: 'Balanced' }] : []),
                { value: 'time', label: 'By time' },
                { value: 'group', label: 'By group' },
              ]}
            />
            {answers.split_strategy === 'time' && (
              <SelectField
                label="Which column holds the date or time?"
                error={errors.time_column}
                value={selected(answers.time_column)}
                onChange={(event) => change({ time_column: picked(event.target.value) })}
              >
                <option value={NOT_CHOSEN}>Choose a column</option>
                {columnOptions}
              </SelectField>
            )}
            {answers.split_strategy === 'group' && (
              <SelectField
                label="Which column holds the group?"
                hint="Such as a customer ID"
                error={errors.group_column}
                value={selected(answers.group_column)}
                onChange={(event) => change({ group_column: picked(event.target.value) })}
              >
                <option value={NOT_CHOSEN}>Choose a column</option>
                {columnOptions}
              </SelectField>
            )}
            <div>
              <label htmlFor="test-size" className="font-medium">
                How much goes to the test set?
              </label>
              <div className="mt-3 flex max-w-md items-center gap-5">
                <input
                  id="test-size"
                  type="range"
                  min={5}
                  max={50}
                  step={5}
                  value={Math.round(answers.test_size * 100)}
                  aria-valuetext={`${Math.round(answers.test_size * 100)} percent`}
                  onChange={(event) => change({ test_size: Number(event.target.value) / 100 })}
                  className="grow cursor-pointer accent-white"
                />
                <output htmlFor="test-size" className="w-12 text-right">
                  {Math.round(answers.test_size * 100)}%
                </output>
              </div>
            </div>
            <Choices
              label="Which kind of model will you use?"
              value={answers.model_family}
              onChange={(model_family) => change({ model_family })}
              options={[
                { value: 'unsure', label: 'Not sure' },
                { value: 'linear', label: 'Linear' },
                { value: 'tree', label: 'Tree-based' },
              ]}
            />
            <SelectField
              label="How long may it take?"
              value={answers.time_limit_minutes}
              onChange={(event) => change({ time_limit_minutes: Number(event.target.value) })}
            >
              {[5, 10, 20, 30, 60].map((minutes) => (
                <option key={minutes} value={minutes}>
                  {minutes} minutes
                </option>
              ))}
            </SelectField>
            <Choices
              label="May AI help with unclear choices?"
              hint="AI sees column names, your description and summary numbers. It never sees your rows."
              value={answers.use_ai}
              onChange={(use_ai) => change({ use_ai })}
              options={[
                { value: true, label: 'Yes' },
                { value: false, label: 'No, use standard rules only' },
              ]}
            />
          </div>
        </details>
      </div>

      <p role="alert" className="mt-5 text-problem empty:hidden">
        {errors.form ?? (Object.keys(errors).length > 0 && 'Please check the answers marked above.')}
      </p>
      <div className="mt-7 flex flex-wrap items-center gap-6">
        <button type="submit" disabled={busy} className="silver-button cursor-pointer px-8 py-3 disabled:cursor-wait disabled:opacity-70">
          {busy ? 'Saving…' : 'Start'}
        </button>
        <Link to="/dashboard" className="text-muted transition-colors hover:text-fg">
          Do this later
        </Link>
      </div>
    </form>
  )
}
