import { AuthForm } from '../components/auth/AuthForm'
import { usePageTitle } from '../hooks/usePageTitle'

export function SignupPage() {
  usePageTitle('Create account')
  return <AuthForm key="signup" mode="signup" />
}
