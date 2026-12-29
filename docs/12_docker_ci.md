# 12 — Container and CI

**Status:** Phase 5. The API runs in a Linux container, and GitHub Actions checks every push.

## 1. Run it (Windows PowerShell)

```powershell
python -m veltrix.serving.bundle      # export production models to dist/model-bundle
docker compose up --build             # http://127.0.0.1:8000/docs
docker compose down
```

`VELTRIX_PORT` changes the local port. `VELTRIX_BUNDLE_DIR` points to another bundle.

## 2. Model bundle ([`bundle.py`](../src/veltrix/serving/bundle.py))

The local MLflow registry stores absolute artifact paths (`file:///C:/Users/...`), so mounting `mlflow.db` in a Linux container cannot work. A bundle is a plain folder with the production version of each model and a `bundle.json` holding versions, run ids, tags and the SHA-256 of every file.

- **The quality gate still decides.** Only versions with the `production` alias are exported. The pump model has none, so the bundle records the reason and its endpoint keeps answering 503.
- **Checked before loading.** Changed, missing or extra files: that model is not loaded. This catches damage and incomplete copies. It is not a signature, because whoever can rewrite `bundle.json` can rewrite the hashes too.
- **Safe export.** The new bundle is built aside and swapped in at the end, and a folder that is not a bundle is never overwritten.
- **`VELTRIX_MODEL_BUNDLE`** selects the bundle. Without it, the service reads the registry as before.

**Code and models are separate on purpose.** The image contains no model, so CI can build it from Git alone, and a model rollback does not need a new image. The cost is that two things must be deployed together: the image and the bundle.

## 3. Image ([`Dockerfile`](../Dockerfile))

| Choice | Why |
|--------|-----|
| Two stages | pip and build files stay out of the final image. |
| `requirements/serving.txt`, exact versions with hashes | The container uses the library versions the models were trained with. A test checks it agrees with the CI lock file. |
| `mlflow-skinny` | Loads models without the tracking server and its database libraries. |
| Allowlist `.dockerignore` | Data, `mlflow.db` or `.env` cannot slip into the image. |
| Non-root user, read-only file system, no capabilities, models mounted read-only | Limits what a compromised process can do. |
| Published on `127.0.0.1` only | The API has no authentication yet. |
| Health check on `/ready` | "healthy" means the required models are loaded. |

To change a dependency, edit `requirements/serving.in` or `pyproject.toml`, then lock again:

```powershell
uv pip compile requirements/serving.in --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes --no-header --no-annotate -o requirements/serving.txt
uv pip compile pyproject.toml --extra dev --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes --no-header --no-annotate -o requirements/ci.txt
```

## 4. CI ([`ci.yml`](../.github/workflows/ci.yml))

Runs on every push to `main` and every pull request.

| Job | Steps |
|-----|-------|
| `test` | `ruff check`, `ruff format --check`, all tests on Linux |
| `kubernetes` | Since Phase 8: Terraform creates a kind cluster, both images are deployed, and security and rollout are checked (docs/15) |
| `container` | Trains tiny demo models, exports them as a bundle, builds the image, waits until it is healthy, then calls the endpoints with valid and invalid input |

The demo models ([`smoke_models.py`](../tests/smoke_models.py)) learn a sine wave in seconds. They prove that packaging and serving work and say nothing about accuracy. The real models are not in Git, so CI does not test them; section 5 does.

Actions are pinned to a commit, and the workflow token can only read the repository.

## 5. Verification with the real models

Checked on 2026-12-26 on the development laptop (Docker Desktop, 7.7 GB RAM), with the three production models:

| Check | Result |
|-------|--------|
| Two forecast requests and one leak check, compared with the service running on Windows from the registry | Identical JSON responses |
| Time until healthy | 29 s. Under heavy memory pressure on the same laptop it once took more than 85 s, so the health check allows 180 s to start |
| Latency, 40 requests each | Forecast (both horizons): median 44 ms, p95 52 ms. Leak check: median 9 ms, p95 11 ms |
| Memory | About 800 MB, so the limit is 1.5 GB |
| Image size | 191 MB compressed, 865 MB on disk |
| Writing to `/app` or `/models` as the service user (uid 10001) | Refused: read-only file system |

Three requests prove the packaging, not the accuracy. Accuracy is in docs/06 to docs/08.

## 6. Three bugs only the container showed

1. **Hidden database call.** `mlflow.models.get_model_info()` on a local folder still queries the tracking database for the logged model. The service now reads the signature from the `MLmodel` file.
2. **Windows path inside the leak model.** MLflow stores the absolute path of a "model from code" and takes its base name on load. On Linux, `C:\...\serving_model.py` has no `/`, so the base name is the whole string and loading fails. The export rewrites it to the file name. All 172 tests on Windows had passed with this bug present.
3. **Folder permissions.** Found by the first CI run. On Linux the exported model folders kept mode 700 from a temporary folder, so the container's user saw them as empty and the service reported a checksum mismatch. The export now sets 755/644, and an unreadable folder is reported as unreadable.

## 7. Not yet

- Publishing the image to a registry (the "CD" part). CI builds and tests it, then throws it away.
- Authentication and rate limiting.
- Vulnerability scanning of the image.

## 8. Interview answer

> "The image holds only code. Models are exported from the registry as a checksummed bundle and mounted read-only, so a model rollback needs no rebuild and the quality gate still decides what is deployable. The image is multi-stage, runs as non-root on a read-only file system, and installs a hash-locked dependency list that matches the training versions. CI runs the tests on Linux, then starts the real container and calls it. Running it in a container found three bugs that every unit test on Windows had missed, including a Windows path stored inside an MLflow model."
