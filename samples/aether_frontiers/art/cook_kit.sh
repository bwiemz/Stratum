#!/usr/bin/env bash
# cook_kit.sh <town|nature|ground|folk|props> <blender> <stratum>: builds a kit in Blender and cooks it into a folder of ../world:
# kit, nature, ground, folk or props.
# The sizes of the town's pieces belong into the "kit" lists of ../world/aether_frontiers.stpcg when a piece changes its size.
set -euo pipefail
if [[ $# -ne 3 || ! "$1" =~ ^(town|nature|ground|folk|props)$ ]]; then
    echo "usage: $0 <town|nature|ground|folk|props> <BlenderAgent's blender> <stratum command line tool>" >&2
    exit 2
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$1" in
    town) kit="${here}/../world/kit" name=Town compress=bc1 ;;
    nature) kit="${here}/../world/nature" name=Nature compress=bc3 ;; # needles and grass need the alpha channel
    ground) kit="${here}/../world/ground" name=Ground compress=bc1 ;;
    folk) kit="${here}/../world/folk" name=Folk compress=bc1 ;;
    props) kit="${here}/../world/props" name=Props compress=bc1 ;;
esac
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
"$2" --background --factory-startup --python-exit-code 3 --python "${here}/$1_kit.py" -- "${work}/$1.glb"
# Cook beside the old .stmeta files, so that every asset keeps its id, and drop those of files that are gone.
new="${work}/kit"
mkdir -p "${new}"
if [[ -d "${kit}" ]]; then
    cp -R "${kit}/." "${new}"
    find "${new}" -type f ! -name '*.stmeta' -delete
fi
"$3" import "${work}/$1.glb" --as kit --name "${name}" --compress "${compress}" --out "${new}"
while IFS= read -r -d '' meta; do
    [[ -e "${meta%.stmeta}" ]] || rm -- "${meta}"
done < <(find "${new}" -type f -name '*.stmeta' -print0)
# Copy the new kit beside the old one first: then the old one is gone only for the moment of a rename.
staged="${kit}.new"
rm -rf -- "${staged}"
cp -R "${new}" "${staged}"
rm -rf -- "${kit}"
mv -- "${staged}" "${kit}"
