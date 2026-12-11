#!/usr/bin/env bash
# Install a dedicated Galaxy 25.0 server for focaloop 0.5.5.
#   GALAXY_ROOT=/srv/galaxy-focaloop galaxy/setup_galaxy25.sh
#   GALAXY_ROOT=$HOME/galaxy-focaloop GALAXY_ADMIN_EMAIL=you@example.org galaxy/setup_galaxy25.sh
# Requires: git, python3 >= 3.10, apptainer >= 1.2, outbound HTTPS.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FOCALOOP_VERSION="$(python3 -c 'import sys, xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
print(next(t.text.strip() for t in root.findall("token") if t.attrib.get("name") == "@TOOL_VERSION@"))
' "$REPO/tools/focaloop/macros.xml")"

GALAXY_ROOT="${GALAXY_ROOT:-/srv/galaxy-focaloop}"
GALAXY_RELEASE="${GALAXY_RELEASE:-release_25.0}"
GALAXY_ADMIN_EMAIL="${GALAXY_ADMIN_EMAIL:-admin@example.org}"
FOCALOOP_IMAGE="${FOCALOOP_IMAGE:-docker://ghcr.io/nekrut/focaloop:${FOCALOOP_VERSION}}"
GALAXY_SLOTS_VAL="${GALAXY_SLOTS:-4}"
GALAXY_MEMORY_MB_VAL="${GALAXY_MEMORY_MB:-16384}"
GALAXY_ASSEMBLY_SLOTS_VAL="${GALAXY_ASSEMBLY_SLOTS:-16}"
GALAXY_ASSEMBLY_MEMORY_MB_VAL="${GALAXY_ASSEMBLY_MEMORY_MB:-131072}"

if [ -n "${GALAXY_SINGULARITY_VOLUMES:-}" ]; then
    SINGULARITY_VOLUMES_VAL="$GALAXY_SINGULARITY_VOLUMES"
elif [ -d /cvmfs ]; then
    SINGULARITY_VOLUMES_VAL='$defaults,/cvmfs:/cvmfs:ro'
else
    SINGULARITY_VOLUMES_VAL='$defaults'
fi

command -v apptainer >/dev/null || { echo "apptainer not found" >&2; exit 1; }
mkdir -p "$GALAXY_ROOT"/{config,data/objects,data/tmp,data/jobs,data/tool-data,data/containers/singularity/mulled,images}

if [ ! -d "$GALAXY_ROOT/server/.git" ]; then
    git clone --depth 1 --branch "$GALAXY_RELEASE" https://github.com/galaxyproject/galaxy.git "$GALAXY_ROOT/server"
fi

# Preserve existing id_secret across re-runs so encoded dataset/history IDs stay valid.
secret=""
if [ -f "$GALAXY_ROOT/config/galaxy.yml" ]; then
    secret="$(python3 -c 'import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"^\s*id_secret:\s*(\S+)\s*$", txt, re.M)
val = m.group(1).strip("\x27\"") if m else ""
if val and val != "__ID_SECRET__":
    print(val)
' "$GALAXY_ROOT/config/galaxy.yml")"
fi
if [ -z "$secret" ]; then
    secret="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
fi

sed -e "s#__GALAXY_ROOT__#$GALAXY_ROOT#g" \
    -e "s#__ID_SECRET__#$secret#g" \
    -e "s#__ADMIN_EMAIL__#$GALAXY_ADMIN_EMAIL#g" \
    -e "s#__SINGULARITY_VOLUMES__#$SINGULARITY_VOLUMES_VAL#g" \
    -e "s#__GALAXY_SLOTS__#$GALAXY_SLOTS_VAL#g" \
    -e "s#__GALAXY_MEMORY_MB__#$GALAXY_MEMORY_MB_VAL#g" \
    -e "s#__ASSEMBLY_SLOTS__#$GALAXY_ASSEMBLY_SLOTS_VAL#g" \
    -e "s#__ASSEMBLY_MEMORY_MB__#$GALAXY_ASSEMBLY_MEMORY_MB_VAL#g" \
    "$REPO/galaxy/galaxy_25_focaloop.yml" > "$GALAXY_ROOT/config/galaxy.yml"
sed -e "s#__FOCALOOP_REPO__#$REPO#g" "$REPO/galaxy/focaloop_tool_conf.xml" > "$GALAXY_ROOT/config/focaloop_tool_conf.xml"
cp -f "$REPO/tools/focaloop/tool_data_table_conf.xml.sample" "$GALAXY_ROOT/config/tool_data_table_conf.xml.sample"
[ -f "$GALAXY_ROOT/config/tool_data_table_conf.xml" ] || cp "$REPO/tools/focaloop/tool_data_table_conf.xml.sample" "$GALAXY_ROOT/config/tool_data_table_conf.xml"
for loc_sample in "$REPO"/tools/focaloop/tool-data/*.loc.sample; do
    cp -f "$loc_sample" "$GALAXY_ROOT/data/tool-data/$(basename "$loc_sample")"
done

# Pre-pull the focaloop SIF and link into cached_explicit_singularity's lookup path under $GALAXY_ROOT/images.
sif="$GALAXY_ROOT/images/focaloop_${FOCALOOP_VERSION}.sif"
[ -f "$sif" ] || apptainer pull "$sif" "$FOCALOOP_IMAGE"
cache_link_dir="$GALAXY_ROOT/images/docker:/ghcr.io/nekrut"
mkdir -p "$cache_link_dir"
ln -sfn "$sif" "$cache_link_dir/focaloop:${FOCALOOP_VERSION}"
apptainer exec "$sif" focaloop validate panexpr malariavar geneloop focaloop_query focaloop_bait

# Outbound Range check (tier 3, ENA): expect HTTP 206.
code="$(curl -s -o /dev/null -w '%{http_code}' -r 0-1023 \
    https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/SRR000001/SRR000001.fastq.gz || true)"
echo "ENA range probe: HTTP $code (206 expected)"

cd "$GALAXY_ROOT/server"
GALAXY_INSTALL_PREBUILT_CLIENT=1 GALAXY_CONFIG_FILE="$GALAXY_ROOT/config/galaxy.yml" sh scripts/common_startup.sh
echo "Start:  GALAXY_CONFIG_FILE=$GALAXY_ROOT/config/galaxy.yml $GALAXY_ROOT/server/.venv/bin/galaxyctl start"
