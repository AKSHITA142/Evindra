import { AuthForm } from '../components/auth/AuthForm'
import { usePageTitle } from '../hooks/usePageTitle'

export function LoginPage() {
  usePageTitle('Log in')
  return <AuthForm key="login" mode="login" />
}
