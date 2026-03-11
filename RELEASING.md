# Releasing `openlearn-trace`

## 1) Prep

1. Update version in pyproject.toml.
2. Run checks:

```bash
cd /Users/dchoueiry/Documents/openlearn-trace
pip install -e ".[dev]"
PYTHONPATH=src pytest -q
python -m build
python -m twine check dist/*
```

## 2) Tag and push

Use tags with this format: `vX.Y.Z`.

```bash
git tag v0.1.0
git push origin v0.1.0
```

## 3) Publish

The GitHub Action .github/workflows/publish-openlearn-trace.yml builds and publishes the package on matching tags.

Set up PyPI trusted publishing once:

1. PyPI project: `openlearn-trace`
2. Trusted Publisher:
   - Owner: your GitHub org/user
   - Repository: your openlearn-trace repo
   - Workflow: `publish-openlearn-trace.yml`
   - Environment (optional): `pypi`
