/** How the test rows spread over the groups. */
export function GroupSizes({ sizes }: { sizes: number[] }) {
  const total = sizes.reduce((sum, size) => sum + size, 0)
  return (
    <section aria-labelledby="groups-title">
      <h2 id="groups-title" className="text-section">
        {sizes.length} groups were found
      </h2>
      <p className="mt-2 max-w-[40rem] text-pretty text-soft">
        This is how the {total.toLocaleString('en-US')} test rows spread over them. test_predictions.csv has the group of each row.
      </p>
      <ol className="mt-6 grid gap-4">
        {sizes.map((size, index) => (
          <li key={index} className="grid grid-cols-[5rem_1fr_7rem] items-center gap-x-5">
            <span className="text-soft">Group {index + 1}</span>
            <span aria-hidden="true" className="h-4 rounded-r-sm bg-white/5">
              <span className="block h-full rounded-r-sm bg-[#80848c]" style={{ width: `${(size / total) * 100}%` }} />
            </span>
            <span className="text-right">
              {size.toLocaleString('en-US')} <span className="text-sm text-muted">({Math.round((size / total) * 100)}%)</span>
            </span>
          </li>
        ))}
      </ol>
    </section>
  )
}
