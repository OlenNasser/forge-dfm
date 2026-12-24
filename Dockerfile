FROM python:3.14-slim

# Graphics libraries that the CAD kernel links against, even without a display
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libgl1 libglu1-mesa libxrender1 libxext6 libsm6 libxcursor1 libxft2 libxinerama1 \
      libfontconfig1 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend backend
COPY static static
COPY sample_parts sample_parts
# Fail the build, not the website, if the CAD library cannot start
RUN python -c "import cadquery as cq; assert cq.Workplane().box(1, 1, 1).val().isValid()"

RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app

ENV PYTHONUNBUFFERED=1 \
    FORGEDFM_DATA_DIR=/data \
    FORGEDFM_AI_DAILY_CAD=2 \
    FORGEDFM_AI_MONTHLY_CAD=10 \
    FORGEDFM_AI_REVIEWS_PER_HOUR=5 \
    FORGEDFM_MAX_UPLOAD_MB=50

# Last, so that a new version reuses every layer above
ARG VERSION=""
ENV FORGEDFM_VERSION=$VERSION

EXPOSE 8000
# One worker on purpose: loaded parts and the spending cap live in this process
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
