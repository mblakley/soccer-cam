# Setting up code signing

Maintainer notes for turning on signed Windows releases. The public statement is
the [Code signing policy](../CODE_SIGNING_POLICY.md). Signing is **off**: the
steps in `build-windows-service.yml` are skipped until the repository variable
`SIGNPATH_ENABLED` is `true`.

## Order of operations

NSIS generates the uninstaller while it compiles the installer, so a signed
release compiles `installer.nsi` twice and makes two signing requests:

1. Build the bundle with PyInstaller.
2. Compile `installer.nsi` with `/DUNINSTALLER_OUT=<path>` to obtain the
   uninstaller.
3. **Request 1** (`inner`): sign `SoccerCamService.exe`, `SoccerCamTray.exe` and
   `uninstall.exe`.
4. Put the signed executables back into the bundle.
5. Compile again with `/DSIGNED_UNINSTALLER=<signed uninstall.exe>`. NSIS warns
   that `WriteUninstaller` is never used (warning 6020); that is expected.
6. **Request 2** (`installer`): sign `SoccerCamSetup.exe`.
7. Publish the signed installer.

Third-party binaries in the bundle are left as their projects published them.
The project's own compiled extension module (`_secure_loader_native*.pyd`) has no
version resource and is not signed.

## After the project is accepted

1. In SignPath, add the predefined **GitHub.com** trusted build system to the
   organization, link it to the project, and install the SignPath GitHub App on
   this repository.
2. Create the two artifact configurations below, with the slugs `inner` and
   `installer`.
3. Create a signing policy that requires manual approval, with the approver named
   in the code signing policy, and an API token for a submitter.
4. In the GitHub repository set:
   - secret `SIGNPATH_API_TOKEN`
   - variables `SIGNPATH_ORGANIZATION_ID`, `SIGNPATH_PROJECT_SLUG`,
     `SIGNPATH_SIGNING_POLICY_SLUG`
   - variable `SIGNPATH_ENABLED` = `true`, last
5. Remove the "not yet active" notes from `CODE_SIGNING_POLICY.md` and
   `README.md` once a signed release exists.

Each request waits up to two hours for approval. If it times out, the job fails
and nothing is published.

### Artifact configuration `inner`

```xml
<?xml version="1.0" encoding="utf-8"?>
<artifact-configuration xmlns="http://signpath.io/artifact-configuration/v1">
  <parameters>
    <parameter name="productVersion" required="true" />
  </parameters>
  <zip-file>
    <pe-file-set product-name="Soccer-Cam" product-version="${productVersion}">
      <include path="SoccerCamService.exe" />
      <include path="SoccerCamTray.exe" />
      <include path="uninstall.exe" />
      <for-each>
        <authenticode-sign />
      </for-each>
    </pe-file-set>
  </zip-file>
</artifact-configuration>
```

### Artifact configuration `installer`

```xml
<?xml version="1.0" encoding="utf-8"?>
<artifact-configuration xmlns="http://signpath.io/artifact-configuration/v1">
  <parameters>
    <parameter name="productVersion" required="true" />
  </parameters>
  <zip-file>
    <pe-file path="SoccerCamSetup.exe" product-name="Soccer-Cam" product-version="${productVersion}">
      <authenticode-sign />
    </pe-file>
  </zip-file>
</artifact-configuration>
```

## Check the first signed release by hand

The workflow checks signature status, but not behaviour. On a clean Windows
machine: install, confirm the service starts and the dashboard opens, check the
signature on the installed `uninstall.exe` and both executables, upgrade over a
previous version, and uninstall.
