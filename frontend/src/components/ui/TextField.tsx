import { useId, type ComponentProps } from 'react'

type Props = ComponentProps<'input'> & { label: string; hint?: string; error?: string }

export function TextField({ label, hint, error, ...input }: Props) {
  const id = useId()
  const message = error ?? hint
  return (
    <div>
      <label htmlFor={id} className="mb-1.5 block text-[0.9375rem] font-medium">
        {label}
      </label>
      <input
        id={id}
        aria-invalid={error ? true : undefined}
        aria-describedby={message ? `${id}-message` : undefined}
        className={`w-full rounded-[9px] border bg-ink/60 px-3.5 py-2.5 transition-colors outline-none focus:border-fg ${
          error ? 'border-problem' : 'border-[#5c5f65] hover:border-muted'
        }`}
        {...input}
      />
      {message && (
        <p id={`${id}-message`} className={`mt-1.5 text-sm ${error ? 'text-problem' : 'text-muted'}`}>
          {message}
        </p>
      )}
    </div>
  )
}
