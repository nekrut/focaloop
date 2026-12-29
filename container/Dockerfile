# ghcr.io/nekrut/focaloop:0.5.6
#
# Standalone multi-stage Docker build (no host-staged files required):
#   docker build -f container/Dockerfile -t ghcr.io/nekrut/focaloop:0.5.6 .
# Convert to Apptainer/Singularity SIF for CVMFS/Galaxy:
#   apptainer build focaloop_0.5.6.sif docker-daemon://ghcr.io/nekrut/focaloop:0.5.6
# Or build the SIF directly from container/Apptainer.def:
#   apptainer build focaloop_0.5.6.sif container/Apptainer.def
#
# Licensing: LicenseRef-Mixed-MIT-GPL-CCBY-NC (see DATA_LICENSES.md).

FROM ubuntu:24.04 AS xsra_builder

ARG RUST_TOOLCHAIN=1.88.0
ARG XSRA_VERSION=0.2.29
ARG SQUINT_REPO=https://github.com/veg/squint.git
ARG SQUINT_COMMIT=8b79304b0b881c364ab3d8388a1a8701aed39289
ARG HIFIASM_REPO=https://github.com/nekrut/hifiasm.git
ARG HIFIASM_BRANCH=feat/single-pass-stream
ARG HIFIASM_COMMIT=a8b131bd6e950db384658ea09076d31291b821dc
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential cmake pkg-config \
        clang libclang-dev flex bison libssl-dev zlib1g-dev libbz2-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" \
    && . "$HOME/.cargo/env" \
    && cargo install --locked xsra --version "${XSRA_VERSION}" --root /usr/local \
    && /usr/local/bin/xsra --version \
    && git clone "${SQUINT_REPO}" /tmp/squint \
    && git -C /tmp/squint checkout "${SQUINT_COMMIT}" \
    && test "$(git -C /tmp/squint rev-parse HEAD)" = "${SQUINT_COMMIT}" \
    && (cd /tmp/squint && cargo build --release --bin squint) \
    && install -m 0755 /tmp/squint/target/release/squint /usr/local/bin/squint \
    && rm -rf /tmp/squint \
    && /usr/local/bin/squint -V \
    && git clone --branch "${HIFIASM_BRANCH}" "${HIFIASM_REPO}" /tmp/hifiasm \
    && git -C /tmp/hifiasm checkout "${HIFIASM_COMMIT}" \
    && test "$(git -C /tmp/hifiasm rev-parse HEAD)" = "${HIFIASM_COMMIT}" \
    && make -C /tmp/hifiasm -j"$(nproc)" CXXFLAGS="-g -O3 -msse4.2 -mpopcnt -fomit-frame-pointer -Wall" \
    && install -m 0755 /tmp/hifiasm/hifiasm /usr/local/bin/hifiasm \
    && rm -rf /tmp/hifiasm \
    && /usr/local/bin/hifiasm --version \
    && (/usr/local/bin/hifiasm -h 2>&1 | grep -q -- '--stream-ram-gb') \
    && (/usr/local/bin/hifiasm -h 2>&1 | grep -q -- '--no-write-bin')

FROM mambaorg/micromamba:2.0.5-ubuntu24.04

LABEL org.opencontainers.image.title="focaloop" \
      org.opencontainers.image.version="0.5.6" \
      org.opencontainers.image.description="Stateful streaming genomics tools for ExpressionLoop, VariationLoop, GeneLoop, AssemblyLoop, ChromatinLoop, MetaLoop, BackfillLoop, and Focaloop Query (see DATA_LICENSES.md)" \
      org.opencontainers.image.source="https://github.com/nekrut/focaloop" \
      org.opencontainers.image.licenses="LicenseRef-Mixed-MIT-GPL-CCBY-NC"

ARG THEMISTO_VERSION=3.2.2
ARG TIBERIUS_TAG=v2.0.9

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        iproute2 ca-certificates curl git gcc make libc6-dev libgomp1 libstdc++6 zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/Tiberius /opt/themisto /opt/focaloop/native_cache /opt/focaloop/tiberius_weights /data \
    && chown -R $MAMBA_USER:$MAMBA_USER /opt/Tiberius /opt/themisto /opt/focaloop /data

COPY --from=xsra_builder /usr/local/bin/xsra /usr/local/bin/xsra
COPY --from=xsra_builder /usr/local/bin/squint /usr/local/bin/squint
COPY --from=xsra_builder /usr/local/bin/hifiasm /usr/local/bin/hifiasm
RUN chmod 0755 /usr/local/bin/xsra /usr/local/bin/squint /usr/local/bin/hifiasm

USER $MAMBA_USER

COPY --chown=$MAMBA_USER:$MAMBA_USER container/environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml \
    && micromamba clean --all --yes \
    && rm -f /tmp/environment.yml

ARG MAMBA_DOCKERFILE_ACTIVATE=1

# Install prebuilt Themisto v3.2.2 Linux binary
RUN curl -sSL --fail --retry 5 \
        "https://github.com/algbio/themisto/releases/download/v${THEMISTO_VERSION}/themisto_linux-v${THEMISTO_VERSION}.tar.gz" \
        -o /tmp/themisto.tar.gz \
    && tar -xzf /tmp/themisto.tar.gz -C /tmp \
    && cp -f "/tmp/themisto_linux-v${THEMISTO_VERSION}/themisto" /opt/themisto/themisto \
    && chmod 0755 /opt/themisto/themisto \
    && printf '#!/bin/sh\nLD_LIBRARY_PATH=/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} exec /opt/themisto/themisto "$@"\n' > /opt/conda/bin/themisto \
    && chmod 0755 /opt/conda/bin/themisto \
    && rm -rf /tmp/themisto.tar.gz "/tmp/themisto_linux-v${THEMISTO_VERSION}"

# Install CPU-only TensorFlow + Tiberius v2.0.9 runtime
ENV TF_USE_LEGACY_KERAS=0
RUN git clone --depth 1 --branch v0.2.10 https://github.com/huangnengCSU/compleasm.git /tmp/compleasm \
    && (cd /tmp/compleasm && python -m pip install --no-deps --no-cache-dir .) \
    && rm -rf /tmp/compleasm \
    && python -m pip install --no-cache-dir --no-deps "bricks2marble==0.1.1" "hidten==1.0.0" \
    && python -m pip install --no-cache-dir "tensorflow-cpu==2.18.0" "keras==3.8.0" "rich==13.9.4" "pydantic==2.10.6" \
    && git clone --depth 1 --branch "${TIBERIUS_TAG}" https://github.com/Gaius-Augustus/Tiberius.git /opt/Tiberius \
    && (cd /opt/Tiberius && python -m pip install --no-deps --no-cache-dir .) \
    && chmod +x /opt/Tiberius/tiberius.py /opt/Tiberius/tiberius/*.py

# Bundle all 8 official Tiberius v2 clade weight packs (~225 MB total) so GeneLoop works offline
RUN set -eu; \
    unpack_weights() { \
        url="$1"; dest="$2"; \
        mkdir -p /tmp/tw_stage; rm -rf /tmp/tw_stage/*; \
        curl -sSL --fail --retry 5 "$url" -o /tmp/tw.tar.gz; \
        tar -xzf /tmp/tw.tar.gz -C /tmp/tw_stage; \
        src_dir="$(find /tmp/tw_stage -maxdepth 3 \( -name weights.h5 -o -name model_config.json \) -printf '%h\n' | head -n 1)"; \
        test -n "$src_dir"; \
        rm -rf "/opt/focaloop/tiberius_weights/$dest"; \
        mv "$src_dir" "/opt/focaloop/tiberius_weights/$dest"; \
        rm -rf /tmp/tw.tar.gz /tmp/tw_stage; \
    }; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/tiberius_weights_v2.tar.gz" "tiberius_weights_v2"; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/tiberius_nosm_weights_v2.tar.gz" "tiberius_nosm_weights_v2"; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/vertebrates_weights.tar.gz" "vertebrates_weights"; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/insecta_unmasked_v2.tar.gz" "insecta_unmasked_v2"; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/angiosperms.tar.gz" "angiosperms_weights"; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/fungi.tar.gz" "fungi_weights"; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/chlorophyta.tar.gz" "chlorophyta_weights"; \
    unpack_weights "https://bioinf.uni-greifswald.de/bioinf/tiberius/models/diatoms_unmasked.tar.gz" "diatoms_weights"

# Install Focaloop 0.5.6 and precompile all portable (-msse4.2 -mpopcnt) C99/OpenMP binaries and libs
COPY --chown=$MAMBA_USER:$MAMBA_USER pyproject.toml MANIFEST.in LICENSE README.md DATA_LICENSES.md Makefile /opt/focaloop/src/
COPY --chown=$MAMBA_USER:$MAMBA_USER DATA_LICENSES.md /opt/focaloop/DATA_LICENSES.md
COPY --chown=$MAMBA_USER:$MAMBA_USER scripts /opt/focaloop/src/scripts
COPY --chown=$MAMBA_USER:$MAMBA_USER blueprints /opt/focaloop/src/blueprints
COPY --chown=$MAMBA_USER:$MAMBA_USER focaloop /opt/focaloop/src/focaloop
RUN (cd /opt/focaloop/src && FOCALOOP_PORTABLE_ISA=1 make install-native PREFIX=/opt/conda PYTHON=python) \
    && python -m pip install --no-deps --no-cache-dir /opt/focaloop/src \
    && FOCALOOP_PORTABLE_ISA=1 \
       FOCALOOP_BUILD_NATIVE_DIR=/opt/focaloop/native_cache \
       FOCALOOP_NATIVE_CACHE=/opt/focaloop/native_cache \
       FOCALOOP_BIN_CACHE=/opt/focaloop/native_cache \
       python -c "import shutil; from pathlib import Path; from focaloop.galaxy_runners import prebuild_all_native_libs; from focaloop._native_cache import stamp_prebuilt_directory; libs = prebuild_all_native_libs(); sdir = Path('/opt/focaloop/native_cache'); tdir = Path('/opt/conda/share/focaloop/native_cache'); [shutil.copy2(p, tdir / p.name) for p in sdir.iterdir() if p.is_file() and not p.name.startswith('.') and not p.name.endswith('.sha256')]; stamp_prebuilt_directory(sdir); stamp_prebuilt_directory(tdir, sdir); print('Native libs:', len(libs), sorted(libs))" \
    && chmod -R u+rwX,go+rX,go-w /opt/focaloop /opt/Tiberius /opt/themisto

# Built-in legacy blueprints
COPY --chown=$MAMBA_USER:$MAMBA_USER blueprints/panexpr/blueprint.focaloop.yml /opt/focaloop/blueprints/panexpr/
COPY --chown=$MAMBA_USER:$MAMBA_USER blueprints/malariavar/blueprint.focaloop.yml /opt/focaloop/blueprints/malariavar/
COPY --chown=$MAMBA_USER:$MAMBA_USER blueprints/geneloop/blueprint.focaloop.yml /opt/focaloop/blueprints/geneloop/
COPY --chown=$MAMBA_USER:$MAMBA_USER blueprints/focaloop_query/blueprint.focaloop.yml /opt/focaloop/blueprints/focaloop_query/
COPY --chown=$MAMBA_USER:$MAMBA_USER blueprints/focaloop_bait/blueprint.focaloop.yml /opt/focaloop/blueprints/focaloop_bait/

ENV FOCALOOP_BLUEPRINT_PATH=/opt/focaloop/blueprints \
    FOCALOOP_NATIVE_DIR=/opt/focaloop/native_cache \
    FOCALOOP_NATIVE_CACHE=/opt/focaloop/native_cache \
    FOCALOOP_BIN_CACHE=/opt/focaloop/native_cache \
    FOCALOOP_PORTABLE_ISA=1 \
    TIBERIUS_WEIGHTS_DIR=/opt/focaloop/tiberius_weights \
    TF_USE_LEGACY_KERAS=0 \
    PANEXPR_DESEQ2_CPUS=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/focaloop/native_cache:/opt/Tiberius:/opt/Tiberius/tiberius:/opt/conda/bin:$PATH

# Install official standalone kallisto v0.51.1 Linux binary (avoids hdf5 2.x ABI mismatch in older bioconda builds)
RUN curl -sSL --fail --retry 5 \
        "https://github.com/pachterlab/kallisto/releases/download/v0.51.1/kallisto_linux-v0.51.1.tar.gz" \
        -o /tmp/kallisto.tar.gz \
    && tar -xzf /tmp/kallisto.tar.gz -C /tmp \
    && install -m 0755 /tmp/kallisto/kallisto /opt/conda/bin/kallisto \
    && rm -rf /tmp/kallisto.tar.gz /tmp/kallisto

# Build-time smoke verification across all 7 Focaloop engines, SQUINT, Tiberius + 8 weights, streaming hifiasm, Kraken2, FastGA, and CLI tools
RUN focaloop --version \
    && focaloop validate panexpr malariavar geneloop focaloop_query focaloop_bait \
    && xsra --version \
    && squint -V \
    && tiberius.py --help >/dev/null \
    && python -c "import subprocess; \
from focaloop.geneloop.seed import detect_tiberius_runtime, discover_tiberius_weights; \
from focaloop.malariavar.logan_var import ensure_var_logan_bins; \
rt = detect_tiberius_runtime(); assert rt['backend'] == 'native', rt; \
models = ('mammalia_softmasking_v2','mammalia_nosofttmasking_v2','vertebrates','insecta','angiosperms','fungi','chlorophyta','diatoms'); \
found = {m: discover_tiberius_weights(m) for m in models}; \
assert all(found.values()), found; \
prep, pile = ensure_var_logan_bins(); \
r = subprocess.run([str(prep),'1.5','0','-','0','0','3.0'], input='>0 ka:f:12.0'+chr(10)+('ACGT'*8500)+chr(10), capture_output=True, text=True, check=True); \
tiles = [ln for ln in r.stdout.splitlines() if ln.startswith('>')]; \
assert len(tiles) >= 16 and 'c' in tiles[0], tiles[:3]; \
print('FOCALOOP_051_DOCKER_VERIFIED_OK', len(found), prep, len(tiles))" \
    && ((bwa 2>&1 || true) | grep -q '^Version: 0.7') && bwa-mem2 version && strobealign --version \
    && minimap2 --version && bowtie2 --version && hisat2 --version \
    && salmon --version && piscem --version && kallisto version \
    && samtools --version && bcftools --version \
    && miniprot --version && diamond version && stringtie --version && compleasm -h >/dev/null \
    && hifiasm --version \
    && (hifiasm -h 2>&1 | grep -q -- '--stream-ram-gb') \
    && (hifiasm -h 2>&1 | grep -q -- '--no-write-bin') \
    && ((FastGA 2>&1 || true) | grep -q 'Usage: FastGA') \
    && kraken2 --version \
    && megahit --version && spades.py --version && metabat2 --help >/dev/null && sylph --version && skani --version && mmseqs version \
    && focaloop assemblyloop --help >/dev/null \
    && focaloop chrom-align --help >/dev/null \
    && focaloop chromatinloop --help >/dev/null \
    && focaloop metaloop --help >/dev/null \
    && focaloop backfillloop --help >/dev/null \
    && test -f /opt/focaloop/DATA_LICENSES.md \
    && test -x /opt/themisto/themisto && test -x /opt/conda/bin/themisto

WORKDIR /data
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh"]
CMD ["focaloop", "--help"]
