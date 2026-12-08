#!/usr/bin/env bash
# Render Manim scenes and copy them into ../videos/.
#   ./render.sh file.py:Scene ...                        draft (1024 x 416, 15 fps) -> videos/scene.mp4 (MyScene -> my_scene)
#   ./render.sh -qh file.py:Scene ...                    final (2304 x 936, 60 fps)
#   ./render.sh -qh file.py:Scene@section=name ...       render with sections, copy only that section -> videos/name.mp4
#                                                        e.g. outlook_en.py:OutlookEN@conclusion_combineren=outlook
#   ./render.sh -qh 'file.py:Scene@*'                    render with sections, copy every named section -> videos/<section>.mp4
# 2304 x 936 = the slide area below the title (1920 x 936 on this deck) plus spare width that
# includes/full-bleed.html crops to the window (see style.py). Simplified from ~/defense/presentation/anim/render.sh.
set -euo pipefail
cd "$(dirname "$0")"
QUALITY=-ql
if [[ ${1:-} == -q* ]]; then QUALITY=$1; shift; fi
declare -A RES=([-ql]=1024,416 [-qm]=1536,624 [-qh]=2304,936)
declare -A DIR=([-ql]=416p15 [-qm]=624p30 [-qh]=936p60)
MANIM=${MANIM:-$( (ls -d ~/miniconda3/envs/defense ~/miniconda/envs/defense 2>/dev/null || true) | head -1)/bin/manim}

[[ $# -eq 0 ]] && { echo "usage: $0 [-ql|-qm|-qh] file.py:Scene[@section=name] ..."; exit 1; }
mkdir -p ../videos
for job in "$@"; do
  spec=${job#*:}; file=${job%%:*}
  scene=${spec%%@*}; section=""; out=""
  if [[ $spec == *@*=* ]]; then rest=${spec#*@}; section=${rest%%=*}; out=${rest#*=}; fi
  [[ $spec == *@\* ]] && section='*'
  extra=(); [[ -n $section ]] && extra=(--save_sections --disable_caching)
  "$MANIM" "$QUALITY" -r "${RES[$QUALITY]}" "${extra[@]}" --media_dir ../build_anim "$file" "$scene" 2>&1 \
    | grep -E 'Error|Traceback|Rendered' || true
  dir="../build_anim/videos/${file%.py}/${DIR[$QUALITY]}"
  if [[ $section == '*' ]]; then
    for src in "$dir"/sections/"${scene}"_*.mp4; do
      name=$(basename "$src" .mp4); name=${name#"${scene}"_[0-9][0-9][0-9][0-9]_}
      [[ $name == autocreated ]] && continue
      cp "$src" "../videos/$name.mp4"; echo "-> videos/$name.mp4"
    done
    continue
  elif [[ -n $section ]]; then
    src=$(ls "$dir"/sections/"${scene}"_*_"${section}".mp4)
  else
    src="$dir/$scene.mp4"
    out=$(sed -E 's/([a-z])([A-Z])/\1_\2/g' <<< "$scene" | tr 'A-Z' 'a-z')
  fi
  cp "$src" "../videos/$out.mp4"
  echo "-> videos/$out.mp4"
done
