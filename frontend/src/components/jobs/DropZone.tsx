import { useState, type DragEvent } from 'react'

type Props = { hint: string; onFile: (file: File) => void }

export function DropZone({ hint, onFile }: Props) {
  const [over, setOver] = useState(false)

  function drop(event: DragEvent) {
    event.preventDefault()
    setOver(false)
    const file = event.dataTransfer.files[0]
    if (file) onFile(file)
  }

  return (
    <label
      onDragOver={(event) => {
        event.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      className={`grid cursor-pointer justify-items-center rounded-xl border border-dashed px-6 py-14 text-center transition-colors has-focus-visible:outline-2 has-focus-visible:outline-offset-4 has-focus-visible:outline-fg sm:py-20 ${
        over ? 'border-fg bg-raised' : 'border-[#5c5f65] hover:border-muted hover:bg-raised/40'
      }`}
    >
      <input
        type="file"
        accept=".csv,text/csv"
        className="sr-only"
        onChange={(event) => {
          const file = event.target.files?.[0]
          if (file) onFile(file)
          event.target.value = '' // so the same file can be picked again after an error
        }}
      />
      <svg viewBox="0 0 48 48" aria-hidden="true" className="size-12 fill-none stroke-soft stroke-[1.75]">
        <path d="M24 31V11m0 0-8 8m8-8 8 8M9 30v6a3 3 0 0 0 3 3h24a3 3 0 0 0 3-3v-6" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <span className="mt-5 text-xl font-medium">Drop your CSV here</span>
      <span className="silver-button mt-5 px-6 py-2.5">Choose a file</span>
      <span className="mt-5 text-[0.9375rem] text-muted">{hint}</span>
    </label>
  )
}
