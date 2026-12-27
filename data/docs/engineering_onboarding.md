# NovaCloud Engineering Onboarding

## Before your first day

Your manager requests a company laptop and assigns an onboarding buddy. People Operations sends account setup instructions to your personal email. Never forward company credentials or onboarding links to another person.

## First-day access

Enroll in multi-factor authentication (MFA) before accessing company systems. Sign in to the identity portal with your company account, then request access to the code-hosting organization and team-specific repositories through the access request form. Your manager approves repository access; Security reviews production access separately.

## Development environment

Install the supported editor and language runtime listed in the engineering handbook. Clone only the repositories approved for your team, follow each repository's setup instructions, and run its local tests before opening a change. Store secrets in the approved secrets manager; never commit credentials, API keys, or production data to source control.

## Pull requests and support

Open a pull request with a concise summary, test results, and any migration or rollout notes. Obtain one review from a code owner and required checks must pass before merge. Use #engineering-help for development questions and the IT support portal for device or account issues. Your onboarding buddy schedules a first-week environment check-in.