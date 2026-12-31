import type { ReactNode } from 'react'

type Props = { label: ReactNode; detail?: ReactNode; checked: boolean; onChange: (checked: boolean) => void }

/** A yes-or-no answer with room to explain it. */
export function CheckRow({ label, detail, checked, onChange }: Props) {
  return (
    <label className="flex cursor-pointer items-start gap-3.5 border-line py-3.5 not-last:border-b">
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        className="mt-1 size-4.5 shrink-0 cursor-pointer accent-white"
      />
      <span className="min-w-0">
        <span className="block font-medium break-words">{label}</span>
        {detail && <span className="block text-sm text-pretty break-words text-muted">{detail}</span>}
      </span>
    </label>
  )
}
