# Setting up code signing

Maintainer checklist for turning on signed Windows releases with
[Azure Artifact Signing](https://learn.microsoft.com/azure/artifact-signing/overview).
The public statement is the [Code signing policy](../CODE_SIGNING_POLICY.md).

Signing is **off** until the repository variable `AZURE_SIGNING_ENABLED` is
`true`, and then runs only for `v*` release tags. `build-windows-service.yml`
has two jobs with the same steps, and exactly one runs:

- `build` — pull requests, `main`, and release tags while signing is off. No
  environment, no approval, unsigned, exactly as before.
- `build-signed` — release tags while signing is on. Runs in the
  `release-signing` environment, so it waits for **one** approval per release,
  before the job starts; that approval covers both signing steps.

## 1. Azure: account, identity, certificate profile

Follow the [quickstart](https://learn.microsoft.com/azure/artifact-signing/quickstart).
Public Trust for an individual developer requires a US or Canadian address, a
paid (not free or trial) subscription, and a billing account of type
**Individual** whose legal name and sold-to address match your government ID.

1. In the subscription, **Resource providers** → register `Microsoft.CodeSigning`.
2. Create an **Artifact Signing account** (Basic tier) in a supported region.
   Note its name and the region's endpoint, for example
   `https://eus.codesigning.azure.net` for East US.
3. On the account, **Access control (IAM)** → assign yourself
   **Artifact Signing Identity Verifier**.
4. **Identity validations** → **Individual** → **New identity** → **Public**.
   Complete the Verified ID flow (government ID, Microsoft Authenticator) when
   the status shows **Action Required**. Wait for **Completed**.
5. **Certificate profiles** → **Create** → **Public Trust**. Pick the completed
   identity validation. Note the profile name.

## 2. Entra: an app that GitHub signs in as (no secret)

1. **Microsoft Entra ID** → **App registrations** → **New registration**
   (single tenant). Note the **Application (client) ID** and **Directory
   (tenant) ID**. Do not create a client secret.
2. On the signing account, **Access control (IAM)** → assign the app
   **Artifact Signing Certificate Profile Signer**.
3. On the app, **Certificates & secrets** → **Federated credentials** →
   **Add credential** → scenario **GitHub Actions deploying Azure resources**:
   - Organization `mblakley`, repository `soccer-cam`
   - Entity type **Environment**, name `release-signing`
   - This fills in issuer `https://token.actions.githubusercontent.com`,
     audience `api://AzureADTokenExchange` and subject
     `repo:mblakley/soccer-cam:environment:release-signing`. The subject must
     match exactly.

## 3. GitHub: the `release-signing` environment

**Settings → Environments → New environment** `release-signing`:

- **Required reviewers**: yourself. (Leave "Prevent self-review" off — you are
  the only maintainer and push the tags yourself.)
- **Deployment branches and tags** → **Selected branches and tags** → add a
  **tag** rule `v*`. Remove any branch rules, so only release tags can use it.

Create the environment before setting `AZURE_SIGNING_ENABLED`, so a release is
never built against an unprotected environment.

## 4. GitHub: repository variables

**Settings → Secrets and variables → Actions → Variables** (repository
variables, not environment variables: `AZURE_SIGNING_ENABLED` is read before
the environment is chosen). None of these is a secret; no secret is needed.

| Variable | Value |
|---|---|
| `AZURE_CLIENT_ID` | Application (client) ID of the app |
| `AZURE_TENANT_ID` | Directory (tenant) ID |
| `AZURE_SUBSCRIPTION_ID` | Subscription holding the signing account |
| `AZURE_SIGNING_ENDPOINT` | Region endpoint, e.g. `https://eus.codesigning.azure.net` |
| `AZURE_SIGNING_ACCOUNT` | Artifact Signing account name |
| `AZURE_SIGNING_CERTIFICATE_PROFILE` | Certificate profile name |
| `AZURE_SIGNING_ENABLED` | `true` — set this one last |

## 5. First signed release

Push a `v*` tag and approve the `build-signed` job when GitHub asks. The job
then signs `SoccerCamService.exe`, `SoccerCamTray.exe`
and `uninstall.exe`, builds the installer around them, signs
`SoccerCamSetup.exe`, and fails the job if any of the four does not have a
valid Authenticode signature.

Then, on a clean Windows machine: install, confirm the service starts and the
dashboard opens, check the signatures on both executables and the installed
`uninstall.exe`, upgrade over a previous version, and uninstall. Finally remove
the "not yet active" notes from `CODE_SIGNING_POLICY.md` and `README.md`.

## Why the installer is compiled twice

NSIS generates the uninstaller while it compiles the installer. A signed build
compiles `installer.nsi` once with `/DUNINSTALLER_OUT=<path>` to get the
uninstaller, signs it with the two executables, then compiles again with
`/DSIGNED_UNINSTALLER=<path>` (NSIS warning 6020 is expected). Third-party
binaries in the bundle and the project's `_secure_loader_native*.pyd` (no
version resource) are not signed.
