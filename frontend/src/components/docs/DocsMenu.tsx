import { docsSections } from './sections'

type Props = { activeId: string }

export function DocsMenu({ activeId }: Props) {
  const links = docsSections.map(({ id, title }) => (
    <li key={id}>
      <a
        href={`#${id}`}
        aria-current={id === activeId ? 'location' : undefined}
        className={`block py-1.5 transition-colors hover:text-fg ${id === activeId ? 'text-fg' : 'text-muted'}`}
      >
        {title}
      </a>
    </li>
  ))

  return (
    <nav aria-label="Docs sections" className="text-[0.9375rem]">
      <ul className="sticky top-28 max-lg:hidden">{links}</ul>
      <details className="rounded-[10px] border border-line px-4 py-3 lg:hidden">
        <summary className="cursor-pointer">On this page</summary>
        <ul className="mt-2">{links}</ul>
      </details>
    </nav>
  )
}
