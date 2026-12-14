# Publishing CalibraGate to PyPI

The package is ready to publish:
- the version comes from `calibragate/__init__.py`;
- `python -m build` produces a wheel and an sdist that pass `twine check --strict`;
- the wheel ships the report template and `py.typed`.

Publishing uses **Trusted Publishing**: GitHub Actions proves its identity to PyPI with a short-lived OIDC token, so no
API token is stored anywhere.

## One-time setup (about 10 minutes)

1. **Create accounts** on [pypi.org](https://pypi.org/account/register/) and
   [test.pypi.org](https://test.pypi.org/account/register/). They are separate sites with separate accounts. Turn on
   two-factor authentication; PyPI requires it.
2. **Add a pending publisher** on each site. On PyPI, go to *Your account → Publishing → Add a new pending publisher
   → GitHub*. On TestPyPI, use the same page there.

   | Field | PyPI | TestPyPI |
   |---|---|---|
   | PyPI project name | `calibragate` | `calibragate` |
   | Owner | `Micky659` | `Micky659` |
   | Repository name | `calibragate` | `calibragate` |
   | Workflow name | `release.yml` | `release.yml` |
   | Environment name | `pypi` | `testpypi` |

   A pending publisher reserves the name until the first upload. The name was still free on 2026-12-14.
3. **Create the two environments on GitHub.** Go to *repo Settings → Environments → New environment* and create
   `pypi` and `testpypi`. For `pypi`, add yourself under *Required reviewers*, so every release waits for your click.

## Release

1. **Dry run on TestPyPI.** Go to *Actions → release → Run workflow* and choose `testpypi`. Then check that it
   installs:

   ```bash
   python -m venv /tmp/cg && /tmp/cg/bin/pip install -i https://test.pypi.org/simple/ \
       --extra-index-url https://pypi.org/simple/ calibragate
   /tmp/cg/bin/calibragate demo --out /tmp/cg-demo
   ```

2. **Real release.** The workflow refuses a tag that doesn't match `__version__`.

   ```bash
   git tag v0.2.0 && git push origin v0.2.0
   ```

   The workflow runs the tests and builds. It then waits for your approval in the `pypi` environment and
   publishes. The project page is <https://pypi.org/p/calibragate>.

3. **Next versions.** Bump `__version__` in `calibragate/__init__.py`, commit, then tag `vX.Y.Z`. A version
   number can be uploaded only once, even if you delete it later.

## Manual alternative (API token)

Use this only if you'd rather not use Trusted Publishing.

```bash
pip install build twine
python -m build                      # dist/calibragate-0.2.0.tar.gz and .whl
twine check --strict dist/*
twine upload --repository testpypi dist/*   # username __token__, password: a TestPyPI API token
twine upload dist/*                          # username __token__, password: a PyPI API token
```

Create the tokens under *Account settings → API tokens*. Scope them to the `calibragate` project after the first
upload. Never commit a token.

## After the first release

- **README:** change the install line to `pip install calibragate`.
- **Action examples:** use `version: calibragate==0.2.0` instead of the git URL.
- **GitHub Action:** tag the commit as `v0` too, so `uses: Micky659/calibragate@v0` resolves:

  ```bash
  git tag -f v0 && git push -f origin v0
  ```
