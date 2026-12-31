#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

render_view() {
    local view=$1 root=$2 width=$3 samples=$4 frames=$5
    local scene
    for scene in full_scene_check full_scene; do
        VIEW="$view" "${BLENDER:-blender}" -b --factory-startup --python-exit-code 8 \
            --python "src/$scene.py" -- "$root" "$view" "$width" "$samples" "0:$frames:1"
    done
}

render_view phone run 1080 10 350
render_view side run 1024 6 350
render_view rim run/first 768 6 180
render_view hands run/first 768 6 180
python -B src/contact_video.py run
python -B src/two_views.py run
