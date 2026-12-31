import { useId } from 'react'

/** Asks for the share of rows in the test set. The value goes from 0.05 to 0.5. */
export function TestSize({ value, onChange }: { value: number; onChange: (value: number) => void }) {
  const id = useId()
  const percent = Math.round(value * 100)
  return (
    <div>
      <label htmlFor={id} className="font-medium">
        How much goes to the test set?
      </label>
      <div className="mt-3 flex max-w-md items-center gap-5">
        <input
          id={id}
          type="range"
          min={5}
          max={50}
          step={5}
          value={percent}
          aria-valuetext={`${percent} percent`}
          onChange={(event) => onChange(Number(event.target.value) / 100)}
          className="grow cursor-pointer accent-white"
        />
        <output htmlFor={id} className="w-12 text-right">
          {percent}%
        </output>
      </div>
    </div>
  )
}
