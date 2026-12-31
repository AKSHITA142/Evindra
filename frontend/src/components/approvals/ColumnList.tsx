import type { ColumnPlan, Kind, Plan, PlanRequest } from '../../lib/approvals'
import { CheckRow } from '../ui/CheckRow'
import { SelectField } from '../ui/SelectField'
import { TextField } from '../ui/TextField'

const kinds: Record<Kind, string> = {
  discrete: 'Whole number',
  continuous: 'Number with decimals',
  binary: 'Two values',
  nominal: 'Category',
  ordinal: 'Category with an order',
  date: 'Date',
  id: 'ID',
  text: 'Free text',
  metadata: 'Extra information',
}

type Props = {
  columns: PlanRequest['columns']
  plan: Plan
  onChange: (update: Pick<Plan, 'exclude'> | Pick<Plan, 'columns'>) => void
}

/** Every column with its type. The ones to look at come first. */
export function ColumnList({ columns, plan, onChange }: Props) {
  const sorted = [...columns].sort((a, b) => Number(!a.concern) - Number(!b.concern))

  function use(name: string, used: boolean) {
    onChange({ exclude: used ? plan.exclude.filter((other) => other !== name) : [...plan.exclude, name] })
  }

  return (
    <ul className="overflow-hidden rounded-xl border border-line bg-ink/40">
      {sorted.map((column) => {
        const { name, concern, blank_percent } = column
        const current = plan.columns[name]
        const splits = plan.key === name
        const used = !splits && !plan.exclude.includes(name)
        return (
          <li key={name} className="flex border-line not-last:border-b">
            <label className={`flex shrink-0 items-start py-4.5 pr-1 pl-4 sm:pl-5 ${splits ? '' : 'cursor-pointer'}`}>
              <span className="sr-only">Use {name}</span>
              <input
                type="checkbox"
                checked={used}
                disabled={splits}
                onChange={(event) => use(name, event.target.checked)}
                className="mt-0.5 size-4.5 cursor-pointer accent-white disabled:cursor-default"
              />
            </label>
            <details className="group min-w-0 grow">
              <summary className="grid cursor-pointer list-none grid-cols-[1fr_1.25rem] items-center gap-x-5 px-3 py-4 transition-colors hover:bg-raised/60 focus-visible:-outline-offset-2 sm:pr-5 [&::-webkit-details-marker]:hidden">
                <span className="min-w-0">
                  <span className="flex flex-wrap items-baseline gap-x-3">
                    <span className={`font-medium break-all ${used || splits ? '' : 'text-muted line-through'}`}>{name}</span>
                    <span className="text-sm text-muted">
                      {splits ? 'Used only for the split' : used ? kinds[current.kind] : 'Left out'}
                      {blank_percent > 0 && `, ${blank_percent}% blank`}
                    </span>
                  </span>
                  {concern && <span className="mt-0.5 block text-sm text-pretty text-problem">{concern}</span>}
                </span>
                <svg
                  viewBox="0 0 20 20"
                  aria-hidden="true"
                  className="size-5 fill-none stroke-muted stroke-[1.5] transition-transform group-open:rotate-180"
                >
                  <path d="m5 8 5 5 5-5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </summary>
              <ColumnSettings
                values={column.values}
                current={current}
                onChange={(update) => onChange({ columns: { ...plan.columns, [name]: { ...current, ...update } } })}
              />
            </details>
          </li>
        )
      })}
    </ul>
  )
}

type SettingsProps = { values?: string[]; current: ColumnPlan; onChange: (update: Partial<ColumnPlan>) => void }

function ColumnSettings({ values, current, onChange }: SettingsProps) {
  const { kind, min, max, not_future, same_spelling, order } = current
  const limit = (text: string) => (text === '' ? null : Number(text))
  return (
    <div className="grid gap-5 px-3 pt-1 pb-6 sm:pr-5">
      <SelectField
        label="What kind of column is it?"
        value={kind}
        onChange={(event) => {
          const next = event.target.value as Kind
          onChange({ kind: next, order: next === 'ordinal' && order.length === 0 ? (values ?? []) : order })
        }}
      >
        {Object.entries(kinds).map(([value, label]) => (
          <option key={value} value={value}>
            {label}
          </option>
        ))}
      </SelectField>
      {(kind === 'discrete' || kind === 'continuous') && (
        <div>
          <div className="grid max-w-md grid-cols-2 gap-4">
            <TextField label="Lowest possible" type="number" step="any" value={min ?? ''} onChange={(event) => onChange({ min: limit(event.target.value) })} />
            <TextField label="Highest possible" type="number" step="any" value={max ?? ''} onChange={(event) => onChange({ max: limit(event.target.value) })} />
          </div>
          <p className="mt-1.5 text-sm text-muted">Optional. Values outside these limits become blank.</p>
        </div>
      )}
      {kind === 'ordinal' && <OrderList order={order} onChange={(next) => onChange({ order: next })} />}
      {(kind === 'nominal' || kind === 'text' || kind === 'binary') && (
        <CheckRow
          label="Ignore capital letters and extra spaces"
          detail="“Pune” and “PUNE ” become the same value."
          checked={same_spelling}
          onChange={(next) => onChange({ same_spelling: next })}
        />
      )}
      {kind === 'date' && (
        <CheckRow
          label="Make future dates blank"
          detail="Use this when the date can only be in the past."
          checked={not_future}
          onChange={(next) => onChange({ not_future: next })}
        />
      )}
    </div>
  )
}

/** The values from lowest to highest, moved with buttons so it also works with a keyboard. */
function OrderList({ order, onChange }: { order: string[]; onChange: (order: string[]) => void }) {
  function up(index: number) {
    const next = [...order]
    next.splice(index - 1, 2, order[index], order[index - 1])
    onChange(next)
  }
  if (order.length === 0) {
    return <p className="text-sm text-pretty text-problem">This column has too many different values to put in order.</p>
  }
  return (
    <div>
      <p className="font-medium">Order, lowest first</p>
      <ol className="mt-2 max-w-md">
        {order.map((value, index) => (
          <li key={value} className="flex items-center justify-between gap-4 border-line py-2 not-last:border-b">
            <span className="min-w-0 break-words">
              {index + 1}. {value}
            </span>
            {index > 0 && (
              <button
                type="button"
                onClick={() => up(index)}
                aria-label={`Move ${value} up`}
                className="shrink-0 cursor-pointer text-sm text-muted transition-colors hover:text-fg"
              >
                Move up
              </button>
            )}
          </li>
        ))}
      </ol>
    </div>
  )
}
