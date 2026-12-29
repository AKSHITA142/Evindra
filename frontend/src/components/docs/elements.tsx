import type { ReactNode } from 'react'

/** Small building blocks shared by the docs sections. */

export function SubHeading({ children }: { children: ReactNode }) {
  return <h3 className="mt-10 text-xl font-medium tracking-[-0.015em]">{children}</h3>
}

export function P({ children }: { children: ReactNode }) {
  return <p className="mt-4 max-w-[44rem] text-pretty text-soft">{children}</p>
}

type TableProps = { head: string[]; rows: ReactNode[][] }

/**
 * On small screens each row stacks into a block, so nothing scrolls sideways.
 * With three or more columns, each stacked cell also shows its column name.
 */
export function Table({ head, rows }: TableProps) {
  const labelled = head.length > 2
  return (
    <div className="mt-6 overflow-hidden rounded-xl border border-line bg-panel">
      <table className="w-full text-left text-[0.9688rem] max-sm:block">
        <thead className="bg-raised max-sm:sr-only">
          <tr>
            {head.map((title) => (
              <th key={title} scope="col" className="border-b border-line px-5 py-3 font-medium">
                {title}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="max-sm:block">
          {rows.map((cells, index) => (
            <tr
              key={index}
              className="border-line align-top transition-colors not-last:border-b hover:bg-raised/50 max-sm:block max-sm:px-5 max-sm:py-4"
            >
              {cells.map((cell, column) => (
                <td
                  key={column}
                  className={`text-pretty max-sm:block sm:px-5 sm:py-3.5 ${
                    column === 0
                      ? `font-medium text-fg ${labelled ? 'sm:w-[26%]' : 'sm:w-[34%]'}`
                      : 'text-soft max-sm:mt-1.5 sm:border-l sm:border-line'
                  }`}
                >
                  {labelled && column > 0 && (
                    <span aria-hidden="true" className="block text-sm text-muted sm:hidden">
                      {head[column]}
                    </span>
                  )}
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Terms({ items }: { items: [term: string, meaning: ReactNode][] }) {
  return (
    <dl className="mt-6 grid max-w-[44rem] gap-6">
      {items.map(([term, meaning]) => (
        <div key={term}>
          <dt className="font-medium">{term}</dt>
          <dd className="mt-1 text-pretty text-soft">{meaning}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <p className="mt-6 rounded-[10px] border border-line bg-panel px-5 py-4 text-[0.9688rem] text-pretty text-soft">
      {children}
    </p>
  )
}
