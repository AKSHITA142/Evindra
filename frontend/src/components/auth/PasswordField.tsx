import { useState, type ComponentProps } from 'react'
import { TextField } from '../ui/TextField'

type Props = Omit<ComponentProps<typeof TextField>, 'type' | 'label'> & { label?: string }

export function PasswordField({ label = 'Password', ...props }: Props) {
  const [visible, setVisible] = useState(false)
  return (
    <div className="relative">
      <TextField {...props} label={label} type={visible ? 'text' : 'password'} />
      <button
        type="button"
        onClick={() => setVisible(!visible)}
        aria-label={`${visible ? 'Hide' : 'Show'} ${label.toLowerCase()}`}
        className="absolute top-0 right-0 cursor-pointer text-sm text-muted transition-colors hover:text-fg"
      >
        {visible ? 'Hide' : 'Show'}
      </button>
    </div>
  )
}
