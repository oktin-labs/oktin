#!/bin/bash
set -euo pipefail
url=${1:-http://127.0.0.1:18888}
out=${2:-native}
words=(CEDAR PEAR MANGO OLIVE)
mkdir "$out"
for i in 0 1 2 3;do
    awk -v p="$((1200*(i+1)))" -v word="${words[i]}" 'BEGIN{
      print "Read this notebook and find the only dispatch word."
      for (j=0; j<6500; j++){
        if(j==p)print "The only dispatch word is " word "."
        print "Shelf " j " holds " j%123 " folders and " j%17 " pencils."
      }
    }' >"$out/$i.txt"
    pad=0
    for attempt in 1 2 3;do
        jq -nc --rawfile body "$out/$i.txt" --argjson p "$pad" '{model:"Qwen/Qwen4-35B-A3B",temperature:0,stream:false,max_tokens:8,chat_template_kwargs:{enable_thinking:false},messages:[{role:"user",content:($body+(" x"*$p)+"\nPrint just the dispatch word on the first line. Then explain how you found it in two sentences.")}]}' >"$out/$i.json"
        n=$(curl -fsS -H 'Content-Type: application/json' --data-binary @"$out/$i.json" "$url/tokenize" |jq -er .count)
        if [ "$n" = 131064 ];then break;fi
        pad=$((pad+131064-n))
    done
    test "$n" = 131064
done
for mode in cold warm;do
  start=$(date +%s%N)
  pids=()
  for i in 0 1 2 3;do
    curl -fsS --max-time 1200 -H 'Content-Type: application/json' --data-binary @"$out/$i.json" "$url/v1/chat/completions" -o "$out/$mode-$i.json" -w "$mode $i %{http_code} %{time_total}\n" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  echo elapsed_ms=$((($(date +%s%N)-start)/1000000))
  for i in 0 1 2 3;do
    jq -c --arg word "${words[i]}" '[.usage.prompt_tokens,.usage.completion_tokens,.usage.prompt_tokens_details.cached_tokens,(.choices[0].message.content|split("\n")[0]==$word)]' "$out/$mode-$i.json"
    jq -e --arg word "${words[i]}" --arg mode "$mode" '
        .usage.prompt_tokens == 131064 and .usage.completion_tokens == 8 and
        (.choices[0].message.content|split("\n")[0] == $word) and
        .usage.prompt_tokens_details.cached_tokens == (if $mode == "warm" then 131064 else 0 end)
    ' "$out/$mode-$i.json" >/dev/null
    if [[ $mode == warm ]]; then
        diff <(jq -er .choices[0].message.content "$out/cold-$i.json") \
             <(jq -er .choices[0].message.content "$out/warm-$i.json")
    fi
  done
done
