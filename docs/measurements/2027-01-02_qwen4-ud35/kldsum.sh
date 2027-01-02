#!/bin/bash
# kldsum.sh <run .out>...: KLD at positions 38-46, 65, 81; mean; mean without the three highest; top-1 agreement
for f in "$@"; do
  awk -v f="$(basename "$f" .out)" '/^check pos/{p=$3; sub(":","",p); k[p]=$5; a[++n]=$5; if($8=="true")t++}
  END{s=0; for(i=1;i<=n;i++)s+=a[i]; asort(a); r=0; for(i=1;i<=n-3;i++)r+=a[i];
      printf "%s: mean %.6f, without top 3 %.6f, top-1 %d/%d | ", f, s/n, r/(n-3), t, n;
      split("38 39 40 41 42 43 44 45 46 65 81",P," "); for(j=1;j<=11;j++) printf "%s:%s ", P[j], k[P[j]]; print ""}' "$f"
done
