import type { ReactNode } from 'react'

/** One visual per kind of content, so the docs aren't a wall of tables. */

/** What goes in on the left, what comes out on the right. */
export function InOut({ input, steps, outputs }: { input: string; steps: string[]; outputs: string[] }) {
  return (
    <div className="mt-8 grid items-center gap-4 lg:grid-cols-[auto_1fr_auto_1fr_auto] lg:gap-5">
      <span className="justify-self-center rounded-lg border border-dashed border-problem/60 px-4 py-2.5 text-problem">
        {input}
      </span>
      <Connector />
      <div className="panel panel-lit px-7 py-5 max-lg:text-center">
        <p className="text-lg font-medium">Evindra</p>
        <ul className="mt-1 text-[0.9688rem] text-soft">
          {steps.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ul>
      </div>
      <Connector />
      <ul className="grid gap-2 max-lg:justify-items-center">
        {outputs.map((output) => (
          <li key={output} className="rounded-lg border border-fixed/35 px-4 py-1.5 text-[0.9688rem] text-fixed">
            {output}
          </li>
        ))}
      </ul>
    </div>
  )
}

function Connector() {
  return (
    <span
      aria-hidden="true"
      className="mx-auto h-7 w-px bg-linear-to-b from-line to-muted lg:h-px lg:w-full lg:bg-linear-to-r"
    />
  )
}

export function Checklist({ items }: { items: [rule: string, detail: ReactNode][] }) {
  return (
    <ul className="mt-6 grid max-w-[44rem] gap-4">
      {items.map(([rule, detail]) => (
        <li key={rule} className="grid grid-cols-[1.25rem_1fr] gap-3.5">
          <svg viewBox="0 0 20 20" aria-hidden="true" className="mt-1 size-5 fill-none stroke-fixed stroke-2">
            <path d="m4 10.5 4 4 8-9" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <p className="text-pretty text-soft">
            <strong className="font-medium text-fg">{rule}.</strong> {detail}
          </p>
        </li>
      ))}
    </ul>
  )
}

type Question = { ask: string; why: ReactNode; answers: string[] }

/** Each question with the answers a user can give beside it. */
export function Questions({ items }: { items: Question[] }) {
  return (
    <ol className="mt-4">
      {items.map(({ ask, why, answers }) => (
        <li key={ask} className="grid gap-x-12 gap-y-3 border-line py-6 not-last:border-b sm:grid-cols-[1fr_13rem]">
          <div>
            <h3 className="font-medium">{ask}</h3>
            <p className="mt-1 text-pretty text-soft">{why}</p>
          </div>
          <ul aria-label="Possible answers" className="border-l-2 border-line pl-4 text-[0.9688rem] text-muted">
            {answers.map((answer) => (
              <li key={answer}>{answer}</li>
            ))}
          </ul>
        </li>
      ))}
    </ol>
  )
}

type Step = { title: string; body: ReactNode; change?: string }

/** Steps on one line. A lit dot means the step changes the data. */
export function Timeline({ items }: { items: Step[] }) {
  return (
    <ol className="mt-8 max-w-[44rem]">
      {items.map(({ title, body, change }) => (
        <li key={title} className="group relative pb-8 pl-10 last:pb-0">
          <span aria-hidden="true" className="absolute top-3 -bottom-3 left-[7px] w-px bg-line group-last:hidden" />
          <span
            aria-hidden="true"
            className={`absolute top-1.5 left-0 size-[15px] rounded-full border-2 ${
              change ? 'border-fg bg-fg shadow-[0_0_16px_rgb(222_228_240/0.6)]' : 'border-muted bg-ink'
            }`}
          />
          <h3 className="font-medium">{title}</h3>
          <p className="mt-1 text-pretty text-soft">{body}</p>
          {change && <p className="mt-1 text-[0.9688rem] text-fg">{change}</p>}
        </li>
      ))}
    </ol>
  )
}

type Fix = { problem: string; before: string; after: string }

export function BeforeAfter({ items }: { items: Fix[] }) {
  return (
    <ul className="mt-6 grid gap-x-10 gap-y-7 sm:grid-cols-2">
      {items.map(({ problem, before, after }) => (
        <li key={problem}>
          <h4 className="text-[0.9688rem] text-muted">{problem}</h4>
          <p className="mt-2 rounded-t-lg bg-problem/12 px-4 py-2 text-problem">
            <span className="sr-only">Before: </span>
            {before}
          </p>
          <p className="rounded-b-lg bg-fixed/12 px-4 py-2 text-fixed">
            <span className="sr-only">After: </span>
            {after}
          </p>
        </li>
      ))}
    </ul>
  )
}

export function SplitBar() {
  return (
    <div className="mt-6 grid grid-cols-[4fr_1fr] gap-1.5 text-[0.9688rem] max-sm:grid-cols-[3fr_2fr]">
      <p className="rounded-l-lg bg-linear-to-b from-white to-[#c6cad2] px-4 py-4 font-medium text-ink">Training, 80%</p>
      <p className="rounded-r-lg border border-dashed border-muted px-4 py-4">Test, 20%</p>
      <p className="text-soft">Everything is learned here</p>
      <p className="text-soft">Locked until the end</p>
    </div>
  )
}

const shades = ['bg-[#f6f7f8]', 'bg-[#a9acb2]', 'bg-[#6b6f77]', 'bg-[#3b3e44]']

type Range = { upTo: number; label: string; action: ReactNode }

/** A 0 to 100% bar cut into ranges, with what happens in each one. */
export function Scale({ ranges }: { ranges: Range[] }) {
  return (
    <div className="mt-6 max-w-[44rem]">
      <div aria-hidden="true">
        <div className="flex h-3.5 gap-0.5 overflow-hidden rounded-full">
          {ranges.map(({ upTo, label }, index) => (
            <span
              key={label}
              className={shades[index]}
              style={{ width: `${upTo - (ranges[index - 1]?.upTo ?? 0)}%` }}
            />
          ))}
        </div>
        <div className="mt-1.5 flex justify-between text-sm text-muted">
          <span>Nothing missing</span>
          <span>All missing</span>
        </div>
      </div>
      <dl className="mt-4 grid gap-3">
        {ranges.map(({ label, action }, index) => (
          <div key={label} className="grid grid-cols-[0.875rem_1fr] gap-x-3.5 sm:grid-cols-[0.875rem_6.5rem_1fr]">
            <span aria-hidden="true" className={`mt-2 size-3.5 rounded-sm ${shades[index]}`} />
            <dt className="font-medium">{label}</dt>
            <dd className="text-pretty text-soft max-sm:col-start-2">{action}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

/** Dots on a line: one sits far out and is pulled back to the limit. */
export function PullBack() {
  return (
    <div
      role="img"
      aria-label="Most values sit close together. One value far outside the limit is pulled back to the limit."
      className="relative mt-8 h-24 max-w-[44rem] text-sm"
    >
      <span className="absolute inset-x-0 top-12 h-px bg-line" />
      {[6, 11, 15, 18, 22, 25, 29, 34, 41].map((x) => (
        <span key={x} className="absolute top-12 size-3 -translate-1/2 rounded-full bg-soft" style={{ left: `${x}%` }} />
      ))}
      <span className="absolute top-6 left-[52%] h-12 border-l border-dashed border-muted" />
      <span className="absolute top-0 left-[52%] -translate-x-1/2 text-muted">Limit</span>
      <span className="absolute top-12 left-[52%] size-3 -translate-1/2 rounded-full bg-fixed" />
      <span className="absolute top-12 right-[8%] left-[54%] h-0.5 -translate-y-1/2 bg-linear-to-r from-fixed to-problem" />
      <span className="absolute top-12 left-[92%] size-3 -translate-1/2 rounded-full border-2 border-problem bg-ink" />
      <span className="absolute top-18 left-[20%] -translate-x-1/2 text-muted">Normal values</span>
      <span className="absolute top-18 right-0 text-problem">Extreme value</span>
    </div>
  )
}

type Stop = { title: string; see: ReactNode; act: ReactNode }

export function Stops({ items }: { items: Stop[] }) {
  return (
    <ol className="mt-8 grid gap-10 md:grid-cols-3 md:gap-0">
      {items.map(({ title, see, act }, index) => (
        <li key={title} className="relative md:pr-8">
          {index < items.length - 1 && (
            <span aria-hidden="true" className="absolute top-5 left-10 h-px w-full bg-line max-md:hidden" />
          )}
          <span
            aria-hidden="true"
            className="relative grid size-10 place-items-center rounded-full border border-muted bg-raised font-medium"
          >
            {index + 1}
          </span>
          <h3 className="mt-4 text-lg font-medium">{title}</h3>
          <p className="mt-1 text-pretty text-soft">{see}</p>
          <p className="mt-3 text-pretty">{act}</p>
        </li>
      ))}
    </ol>
  )
}

/** File names drawn as small sheets with their extension. */
export function FileList({ items }: { items: [name: string, type: string, use: ReactNode][] }) {
  return (
    <ul className="mt-6 grid gap-x-10 gap-y-7 sm:grid-cols-2">
      {items.map(([name, type, use]) => (
        <li key={name} className="grid grid-cols-[3rem_1fr] gap-4">
          <span
            aria-hidden="true"
            className="grid h-15 items-end rounded-md rounded-tr-2xl border border-muted/50 bg-linear-to-b from-raised to-panel p-1.5 text-xs text-soft"
          >
            {type}
          </span>
          <div>
            <h3 className="font-medium">{name}</h3>
            <p className="mt-0.5 text-[0.9688rem] text-pretty text-soft">{use}</p>
          </div>
        </li>
      ))}
    </ul>
  )
}

type Side = { title: string; items: string[] }

export function TwoSides({ left, right }: { left: Side; right: Side }) {
  return (
    <div className="panel mt-6 grid sm:grid-cols-2">
      {[left, right].map(({ title, items }, index) => (
        <div key={title} className={`p-6 ${index ? 'border-line max-sm:border-t sm:border-l' : ''}`}>
          <h3 className="font-medium">{title}</h3>
          <ul className="mt-3 grid gap-2 text-soft">
            {items.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  )
}

export function Glossary({ items }: { items: [word: string, meaning: string, example: string][] }) {
  return (
    <dl className="mt-6 gap-x-12 sm:columns-2">
      {items.map(([word, meaning, example]) => (
        <div key={word} className="break-inside-avoid pb-6">
          <dt className="font-medium">{word}</dt>
          <dd className="mt-0.5 text-pretty text-soft">{meaning}</dd>
          <dd className="mt-0.5 text-[0.9688rem] text-pretty text-muted">Example: {example}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Faq({ items }: { items: [question: string, answer: ReactNode][] }) {
  return (
    <div className="mt-4 max-w-[44rem]">
      {items.map(([question, answer]) => (
        <details key={question} className="group border-line not-last:border-b">
          <summary className="flex cursor-pointer list-none items-center justify-between gap-6 py-4 font-medium [&::-webkit-details-marker]:hidden">
            {question}
            <svg
              viewBox="0 0 20 20"
              aria-hidden="true"
              className="size-5 shrink-0 fill-none stroke-muted stroke-[1.5] transition-transform group-open:rotate-180"
            >
              <path d="m5 8 5 5 5-5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </summary>
          <p className="pb-5 text-pretty text-soft">{answer}</p>
        </details>
      ))}
    </div>
  )
}
