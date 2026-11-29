# End-to-end run: download -> RxNav normalisation -> SQL build (DuckDB) -> signals -> tests (CPU only)
# Override with --build-arg BASE_IMAGE=... to use a registry mirror.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY sql/ sql/
COPY tests/ tests/
COPY pytest.ini README.md ./
COPY reports/data_manifest.json reports/data_manifest.json

# Keep outputs by mounting the reports directory (it must contain data_manifest.json,
# as the repository's reports/ does):
#   docker run --rm -v "$PWD/reports:/app/reports" faers-drug-safety-signals
CMD ["sh", "-c", "set -e; \
python src/download_data.py && \
python src/normalize_drugs.py && \
python src/build_database.py && \
python src/analysis.py && \
python -m pytest -v"]
