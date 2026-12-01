# usage: awk -v A=HH:MM:SS -v B=HH:MM:SS -f pbatch.awk server.log  (same-day not required: compares "date time" strings)
/Prefill batch,/ {
  ts=substr($1,2) " " $2; if (ts < A || ts > B) next
  match($0,/DP[0-9]/); r=substr($0,RSTART+2,1)
  n[r]++
  for (i=1;i<=NF;i++){
    if($i=="#new-seq:"){v=$(i+1); sub(",","",v); ns[r]+=v}
    if($i=="#new-token:"){v=$(i+1); sub(",","",v); nt[r]+=v; if(v+0>=16000) full[r]++}
    if($i=="#cached-token:"){v=$(i+1); sub(",","",v); ct[r]+=v}
    if($i=="#queue-req:"){v=$(i+1); sub(",","",v); q[r]+=v}
    if($i=="#pending-token:"){v=$(i+1); sub(",","",v); pt[r]+=v}
    if($i=="#running-req:"){v=$(i+1); sub(",","",v); rr[r]+=v}
  }
}
/Experimental shortest-prefill-first/ {
  ts=substr($1,2) " " $2; if (ts < A || ts > B) next
  for (i=1;i<=NF;i++) if ($i ~ /^shortest_uncached=/) {split($i,a,"="); su[++m]=a[2]+0}
}
END {
  for (r=0;r<4;r++) if (n[r]) printf "r%d batches=%d new_seq/batch=%.2f new_tok/batch=%.0f full_chunk_frac=%.2f cached/batch=%.0f queue_req_avg=%.1f pending_tok_avg=%.0f pending_tok_per_queued=%.0f running_avg=%.2f new_tok_total=%.0f\n", r, n[r], ns[r]/n[r], nt[r]/n[r], full[r]/n[r], ct[r]/n[r], q[r]/n[r], pt[r]/n[r], (q[r]>0?pt[r]/q[r]:0), rr[r]/n[r], nt[r]
  if (m) { asort(su); printf "SPF log lines=%d shortest_uncached p10=%d p50=%d p90=%d\n", m, su[int(m*0.1)+1], su[int(m*0.5)+1], su[int(m*0.9)+1] }
}
