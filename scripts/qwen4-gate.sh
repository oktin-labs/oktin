#!/bin/bash
# Compare one complete bench_long series with the January 1 Python worker.
# Accept only JSON data. This checker never imports or runs generated programs.
set -euo pipefail
export LC_ALL=C
if (( $# != 4 )); then
    echo "usage: $0 agx1|dgx1 35|38 SERIES SCORES.jsonl" >&2
    exit 2
fi
# The score file begins with the grading input digests, then one [task, count, sorted zero-based passed case IDs] per task.
case "$1/$2" in
    agx1/35) limits='[326,128.19731,10.16262,26.64344,3.56466]' ;;
    agx1/38) limits='[400,659.67377,45.18008,87.84355,16.27689]' ;;
    dgx1/35) limits='[196,297.72803,12.05180,188.97353,4.47784]' ;;
    dgx1/38) limits='[400,605.92640,23.99200,265.17540,8.67130]' ;;
    *) echo "unknown matrix profile" >&2; exit 2 ;;
esac
d=$3
test -s "$d/hashes"
test -s "$4"
# Keep the token fingerprint in the generator as the single source of truth.
source "$(dirname "$0")/qwen4-inputs.sh"
test "$(sha256sum "$d/hashes" | cut -d' ' -f1)" = "$(matrix_digest "$2")"
names=(speed0 speed1 speed2 orbit repeat archive shelf38 shelf3125 shelf5189 paint deps log limit again)
files=()
for k in "${names[@]}"; do
    test -s "$d/$k.out"
    files+=("$d/$k.out")
done
cmp <(cat "$d"/{paint,deps,log,limit}.out) "$d/answers.jsonl"
jq -es --arg profile "$1/$2" --argjson limits "$limits" --slurpfile records "$4" \
    --arg answers "$(sha256sum "$d/answers.jsonl" | cut -d' ' -f1)" \
    --arg names "${names[*]}" '
    def positive: type == "number" and isfinite and . > 0;
    def count: positive and floor == .;
    def first: split("\n")[0] | gsub("^\\s+|\\s+$";"");
    if $records[0].answers_sha256 != $answers or
       $records[0].fixtures_sha256 != "f02b661b3f8dce10403df648e37d7852d748f481c8ab1052fe1bade65c487dd3"
    then error("scores for different answers or fixtures") else . end |
    $records[1:] as $scores |
    (if $profile|endswith("/35") then 51 else 40 end) as $short |
    if map(.[1].prompt) != [$short,$short,$short,131072,131072,131089,131097,
                            131099,131099,131177,131167,131175,131180,131072]
       or any(.[5:9][]; .[1].n > 32)
    then error("wrong prompt length or retrieval budget") else . end |
    if map(.[0]) != ($names | split(" ")) or
       any(.[]; length != 2 or (.[1] | (.total|positive|not) or (.n|count|not)
         or (.prompt|count|not) or (.out|type!="string" or length==0)))
    then error("incomplete matrix") else . end |
    if ($scores | map(.[0]) | sort) != ["deps","limit","log","paint"] or
       any($scores[]; length != 3 or (.[2]|type) != "array" or
           .[1] != (.[2]|length) or .[2] != (.[2]|unique) or
           any(.[2][]; type!="number" or floor!=. or .<0 or .>=100))
    then error("invalid case IDs") else . end |
    (map({key:.[0],value:.[1]}) | from_entries) as $r |
    if any(.[:3][]; .[1].n!=384) or
       $r.orbit.cached!=0 or $r.repeat.cached!=131072 or
       any([$r.orbit,$r.repeat,$r.again][]; .n!=128) or
       any([$r.paint,$r.deps,$r.log,$r.limit][]; .n>1536)
    then error("wrong token budget or cache state") else . end |
    ($scores | map(.[1]) | add) as $quality |
    (map(.[1].total * 1000000 | round) | add / 1000000) as $time |
    (map(.[1].total)[:3] | sort | .[1]) as $speed |
    ([$r.orbit,$r.repeat,$r.again] | all(.[]; (.out|first)=="XQT84P9K")) as $orbit |
    def exact($s): .out | gsub("^\\s+|\\s+$";"")==$s;
    {profile:$profile,score:$quality,series_s:$time,median384_s:$speed,
     cold_s:$r.orbit.total,repeat_s:$r.repeat.total,
     checks:{quality:($quality >= $limits[0]),series:($time <= $limits[1]),
       short:($speed <= $limits[2]),cold:($r.orbit.total <= $limits[3]),
       repeat:($r.repeat.total <= $limits[4]),
       retrieval:($orbit and ($r.archive|exact("XQT84P9K")) and
                  ($r.shelf38|exact("340")) and ($r.shelf3125|exact("90"))),
       stable:($r.orbit.out==$r.repeat.out and $r.orbit.out==$r.again.out)}}
    | ., (.checks|all)
    ' "${files[@]}"
