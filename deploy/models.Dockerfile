# The model bundle as an image (docs/15). The build context is the bundle:
#   python -m veltrix.serving.bundle --out dist/model-bundle
#   docker build -f deploy/models.Dockerfile -t veltrix-models:local dist/model-bundle
FROM busybox:1.37.0
COPY --chown=10001:10001 . /bundle
USER 10001
