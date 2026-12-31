import type { Intake } from '../../lib/jobs'
import { Choices } from './Choices'

type Family = Intake['model_family']

/** Asked before the start and again in the plan. */
export function ModelFamily({ value, onChange }: { value: Family; onChange: (value: Family) => void }) {
  return (
    <Choices
      label="Do you already have a kind of model in mind?"
      hint="Evindra compares all suitable models either way. If you pick a kind, the results also name the best one of that kind."
      value={value}
      onChange={onChange}
      options={[
        { value: 'unsure', label: 'Not sure', detail: 'Fine for most people' },
        { value: 'linear', label: 'Linear', detail: 'Adds up the effect of each column' },
        { value: 'tree', label: 'Tree-based', detail: 'Asks yes-or-no questions, such as random forest or XGBoost' },
      ]}
    />
  )
}
