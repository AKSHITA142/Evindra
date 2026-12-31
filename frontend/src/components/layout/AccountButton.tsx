import { NavLink } from 'react-router'

/** Opens the account page from the bottom left corner. On phones, Account is in the menu instead. */
export function AccountButton() {
  return (
    <NavLink
      to="/dashboard/account"
      aria-label="Account"
      title="Account"
      className="fixed bottom-5 left-5 z-10 grid size-11 place-items-center rounded-full border border-[#5c5f65] bg-raised text-soft shadow-lg shadow-black/50 transition-colors hover:border-fg hover:text-fg focus-visible:rounded-full aria-[current]:border-fg aria-[current]:text-fg max-sm:hidden"
    >
      <svg viewBox="0 0 24 24" aria-hidden="true" className="size-5.5 fill-none stroke-current stroke-[1.6]">
        <circle cx="12" cy="8" r="3.75" />
        <path d="M4.75 20c.6-3.9 3.5-6 7.25-6s6.65 2.1 7.25 6" strokeLinecap="round" />
      </svg>
    </NavLink>
  )
}
