import type { LogLine } from '../../lib/jobs'

const people = { step: 'Step', ai: 'AI', rule: 'Rule', default: 'Safe default', user: 'You', models: 'Models' }

const clock = (time: string) => new Date(time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })

/** One thing that happened: when, who did it, what and why. */
export function LogRow({ line }: { line: LogLine }) {
  const { time, by, title, text, sure } = line
  return (
    <li className="rise grid gap-x-5 gap-y-0.5 py-2.5 sm:grid-cols-[6.5rem_6.5rem_1fr]">
      <span className="flex gap-3 text-sm leading-relaxed sm:contents">
        <time dateTime={time} className="text-muted tabular-nums">
          {clock(time)}
        </time>
        <span className={by === 'ai' ? 'font-medium text-fixed' : by === 'step' ? 'text-muted' : 'text-soft'}>{people[by]}</span>
      </span>
      <div className="min-w-0 break-words">
        <p className={by === 'step' ? 'font-semibold' : 'font-medium'}>{title}</p>
        {text && <p className="text-sm text-pretty text-soft">{text}</p>}
        {sure !== undefined && <p className="text-sm text-muted">AI is {Math.round(sure * 100)}% sure</p>}
      </div>
    </li>
  )
}
