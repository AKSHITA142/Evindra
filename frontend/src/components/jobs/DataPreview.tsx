import type { Preview } from '../../lib/jobs'

type Props = { preview: Preview; target: string | null; removed: string[] }

/** The first rows of the file. Shows the chosen target and left-out columns as the user answers. */
export function DataPreview({ preview, target, removed }: Props) {
  const look = (column: string) => {
    if (column === target) return 'bg-white/8 text-fg'
    if (removed.includes(column)) return 'text-muted/60 line-through'
    return 'text-soft'
  }
  return (
    <div
      role="region"
      aria-label="First rows of your file"
      tabIndex={0}
      className="overflow-x-auto rounded-xl border border-line bg-panel"
    >
      <table className="w-full text-left text-[0.9375rem] whitespace-nowrap">
        <thead>
          <tr>
            {preview.columns.map((column) => (
              <th key={column} scope="col" className={`border-b border-line px-4 py-2.5 font-medium ${look(column)}`}>
                {column}
                {column === target && <span className="ml-2 text-sm font-normal text-muted">to predict</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {preview.rows.map((row, index) => (
            <tr key={index}>
              {preview.columns.map((column, cell) => (
                <td key={column} className={`max-w-64 truncate px-4 py-2 ${look(column)}`}>
                  {row[cell] || <span className="text-problem">blank</span>}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
