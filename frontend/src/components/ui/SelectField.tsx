import { useId, type ComponentProps } from 'react'

type Props = ComponentProps<'select'> & { label: string; hint?: string; error?: string }

export function SelectField({ label, hint, error, children, ...select }: Props) {
  const id = useId()
  const message = error ?? hint
  return (
    <div>
      <label htmlFor={id} className="mb-2 block font-medium">
        {label}
      </label>
      <div className="relative max-w-md">
        <select
          id={id}
          aria-invalid={error ? true : undefined}
          aria-describedby={message ? `${id}-message` : undefined}
          className={`w-full cursor-pointer appearance-none rounded-[9px] border bg-ink py-2.5 pr-10 pl-3.5 transition-colors outline-none focus:border-fg ${
            error ? 'border-problem' : 'border-[#5c5f65] hover:border-muted'
          }`}
          {...select}
        >
          {children}
        </select>
        <svg
          viewBox="0 0 20 20"
          aria-hidden="true"
          className="pointer-events-none absolute top-3.5 right-3 size-5 fill-none stroke-muted stroke-[1.5]"
        >
          <path d="m5 8 5 5 5-5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      {message && (
        <p id={`${id}-message`} className={`mt-1.5 text-sm ${error ? 'text-problem' : 'text-muted'}`}>
          {message}
        </p>
      )}
    </div>
  )
}
