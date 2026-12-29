type Props = { columns: string[]; picked: string[]; error?: string; onChange: (picked: string[]) => void }

export function ColumnPicker({ columns, picked, error, onChange }: Props) {
  return (
    <fieldset>
      <legend className="font-medium">Should any columns be left out?</legend>
      <p className="mt-0.5 text-[0.9375rem] text-muted">
        Pick IDs, row numbers and anything else a model shouldn't learn from.
      </p>
      <div className="mt-3 flex max-h-56 flex-wrap gap-2.5 overflow-y-auto p-1 -m-1">
        {columns.map((column) => (
          <label
            key={column}
            className="cursor-pointer rounded-full border border-[#5c5f65] px-4 py-1.5 text-[0.9688rem] transition-colors hover:border-muted has-checked:border-problem has-checked:text-problem has-checked:line-through has-focus-visible:outline-2 has-focus-visible:outline-fg"
          >
            <input
              type="checkbox"
              checked={picked.includes(column)}
              onChange={(event) =>
                onChange(event.target.checked ? [...picked, column] : picked.filter((name) => name !== column))
              }
              className="sr-only"
            />
            {column}
          </label>
        ))}
      </div>
      {error && <p className="mt-2 text-sm text-problem">{error}</p>}
    </fieldset>
  )
}
