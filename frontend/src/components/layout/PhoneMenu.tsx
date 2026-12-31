import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'

type Item = { label: string } & ({ to: string } | { onClick: () => void })

const row = 'block w-full cursor-pointer px-5 py-3 text-left transition-colors hover:bg-raised focus-visible:-outline-offset-2'

/** The top bar's links, on screens too narrow to show them side by side. */
export function PhoneMenu({ items }: { items: Item[] }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const closeOutside = (event: Event) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false)
    }
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      setOpen(false)
      button.current?.focus()
    }
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('focusin', closeOutside)
    document.addEventListener('keydown', closeOnEscape)
    return () => {
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('focusin', closeOutside)
      document.removeEventListener('keydown', closeOnEscape)
    }
  }, [open])

  return (
    <div ref={box} className="relative -mr-2 sm:hidden">
      <button
        ref={button}
        type="button"
        aria-expanded={open}
        aria-controls="phone-menu"
        aria-label={open ? 'Close menu' : 'Open menu'}
        onClick={() => setOpen(!open)}
        className="grid size-11 cursor-pointer place-items-center rounded-[9px] text-soft transition-colors hover:text-fg"
      >
        <svg viewBox="0 0 24 24" aria-hidden="true" className="size-6 fill-none stroke-current stroke-[1.75]" strokeLinecap="round">
          <path d={open ? 'm6 6 12 12M18 6 6 18' : 'M4 7.5h16M4 12h16M4 16.5h16'} />
        </svg>
      </button>
      <ul
        id="phone-menu"
        hidden={!open}
        className="absolute top-full right-0 mt-2 w-52 overflow-hidden rounded-xl border border-line bg-panel py-1.5 shadow-[0_20px_50px_rgb(0_0_0/0.6)]"
      >
        {items.map((item) => (
          <li key={item.label}>
            {'to' in item ? (
              <Link to={item.to} onClick={() => setOpen(false)} className={row}>
                {item.label}
              </Link>
            ) : (
              <button
                type="button"
                onClick={() => {
                  setOpen(false)
                  item.onClick()
                }}
                className={row}
              >
                {item.label}
              </button>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}
