# Sign in with GitHub: admin setup (#7923)

The GitHub credential can sign in with OAuth instead of a personal token. The Elitea admin registers one app per deployment, or one per GitHub Enterprise Server instance, under Admin Portal → OAuth apps. Users never register anything: they open the credential, pick **Sign in with GitHub**, and approve.

## Which app type

| | **OAuth App** (recommended) | **GitHub App** |
|---|---|---|
| Provider in the admin form | `GitHub (OAuth App, recommended)` / `GitHub Enterprise Server (OAuth App, recommended)` | `GitHub (GitHub App, installed repos only)` / `GitHub Enterprise Server (GitHub App, installed repos only)` |
| Repos a user reaches | Every repo the user can access, limited by the scopes | Only repos where the App is installed |
| Scopes | Picked per app; default `repo`, `read:org`, `read:user` | None: the App's permissions decide |
| Token | Does not expire (unless the app turns on expiring tokens) | 8 h, renewed for 6 months with a rotating refresh token |
| Same model as | Claude Code, VS Code, `gh` | Bots and installation-limited integrations |

Choose the **OAuth App** when users should work with their own repos. Choose the **GitHub App** when access must be limited to the repos an org owner installs it on.

## Register an OAuth App

1. On GitHub: **Settings → Developer settings → OAuth Apps → New OAuth App**. For an organization, register it under the org's settings so the org owns it.
2. Homepage URL: your Elitea URL. **Authorization callback URL:** `https://<elitea-host>/mcp-auth-callback`.
3. Generate a client secret.
4. In Elitea: Admin Portal → OAuth apps → **New OAuth app**, provider `GitHub (OAuth App, recommended)`, then paste the client ID and secret. Keep or edit the scopes. **Test connection** checks the client ID and secret.

For GitHub Enterprise Server, do the same on the instance (`https://<ghes-host>/settings/developers`). Pick the `GitHub Enterprise Server (OAuth App, recommended)` provider and enter the instance URL. The credential's base URL must be `https://<ghes-host>/api/v3`.

**Org approval.** If an organization restricts OAuth app access, users see its repos only after an org owner approves the app (GitHub → org settings → Third-party access). This is the same step VS Code needs. Elitea has no code for it.

**Revoked tokens.** A user who revokes the app on GitHub, or an org that removes approval, makes runs fail with *"GitHub: your sign-in was revoked or expired. Open the credential and sign in again."*

## Register a GitHub App (option)

1. On GitHub: **Settings → Developer settings → GitHub Apps → New GitHub App**. Callback URL `https://<elitea-host>/mcp-auth-callback`. Keep **Expire user authorization tokens** on.
2. Set the repository permissions the toolkit needs, for example Contents, Issues and Pull requests (read and write), and Metadata (read).
3. Install the App on the accounts or orgs whose repos users should reach.
4. In Elitea, pick the provider `GitHub (GitHub App, installed repos only)`. The admin form shows no scope list.

## Troubleshooting

- **"Page not found" on GitHub's authorize page.** The browser is signed in as an Enterprise Managed User, and that account cannot use apps from outside its enterprise. On the 404 page, use the avatar → account switcher to switch to a personal account. GitHub then shows the consent page. Otherwise, ask the enterprise admin to register an app the enterprise owns.
- **"redirect_uri is not associated with this application."** The callback URL in the GitHub app registration does not match `https://<elitea-host>/mcp-auth-callback`.
- **The account picker.** Sign-in asks GitHub to show the account picker, so a user with several GitHub accounts can choose which one to use.
