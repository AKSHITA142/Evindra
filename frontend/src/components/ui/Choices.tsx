import { useId, type ReactNode } from 'react'

export type Option<T> = { value: T; label: string; detail?: string }

type Props<T> = {
  label: string
  hint?: ReactNode
  error?: string
  options: Option<T>[]
  value: T
  onChange: (value: T) => void
}

/** One question with a few answers to pick from. */
export function Choices<T extends string | boolean | null>({ label, hint, error, options, value, onChange }: Props<T>) {
  const name = useId()
  const detailed = options.some((option) => option.detail)
  return (
    <fieldset>
      <legend className="font-medium">{label}</legend>
      {hint && <p className="mt-0.5 text-[0.9375rem] text-muted">{hint}</p>}
      <div className={`mt-3 ${detailed ? 'grid gap-2.5 sm:grid-cols-3' : 'flex flex-wrap gap-2.5'}`}>
        {options.map((option) => (
          <label
            key={String(option.value)}
            className="cursor-pointer rounded-[9px] border border-[#5c5f65] bg-ink/60 px-4 py-2.5 transition-colors hover:border-muted has-checked:border-fg has-checked:bg-raised has-focus-visible:outline-2 has-focus-visible:outline-offset-4 has-focus-visible:outline-fg"
          >
            <input
              type="radio"
              name={name}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
              className="sr-only"
            />
            <span className="font-medium">{option.label}</span>
            {option.detail && <span className="mt-0.5 block text-[0.9375rem] text-pretty text-muted">{option.detail}</span>}
          </label>
        ))}
      </div>
      {error && <p className="mt-1.5 text-sm text-problem">{error}</p>}
    </fieldset>
  )
}
