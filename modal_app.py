"""Runs the backend on Modal. The website itself is on Vercel. The steps are in backend/README.md.

modal deploy --strategy recreate modal_app.py
"""

from pathlib import Path

import modal

HERE = Path(__file__).parent
CORES = 2

app = modal.App("evindra")

if modal.is_local():
    ignore = modal.FilePatternMatcher.from_file(HERE / ".dockerignore")
    image = modal.Image.from_dockerfile(HERE / "Dockerfile", context_dir=HERE, ignore=ignore)
else:
    image = modal.Image.debian_slim()  # On Modal, the image is already built.


@app.function(
    image=image,
    # DATABASE_URL, OPENAI_API_KEY, OPENAI_MODEL, OPENAI_EFFORT and, for the bucket, AWS_ENDPOINT_URL_S3,
    # AWS_REGION, AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY
    secrets=[modal.Secret.from_name("evindra")],
    env={
        # Users' files are kept in this bucket. Modal's own disk is emptied at every restart.
        "BUCKET_NAME": "evindra-files",
        "COOKIE_SECURE": "true",
        "MAX_UPLOAD_MB": "50",
        "MAX_ROWS": "50000",
        # Without this, the models start one helper for every core of Modal's large machines.
        "LOKY_MAX_CPU_COUNT": str(CORES),
        "OMP_NUM_THREADS": str(CORES),
        "OPENBLAS_NUM_THREADS": str(CORES),
    },
    # Modal stops the server when nobody visits, and starts it for the next visitor. Never more than one, because
    # two would work on the same datasets at once.
    max_containers=1,
    # What is always reserved while it runs, and the most it can use.
    cpu=(0.125, CORES),
    memory=(1024, 4096),
    timeout=600,
)
@modal.concurrent(max_inputs=200)
@modal.asgi_app(label="evindra")
def web():
    from app import pipeline
    from app.main import app as site

    this = modal.Function.from_name("evindra", "web")
    # Otherwise Modal would stop a training when its user closes the page.
    pipeline.stay_awake = lambda awake: this.autoscaler.update(min_containers=int(awake))
    return site
