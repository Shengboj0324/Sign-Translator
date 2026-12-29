#!/usr/bin/env bash
# Builds FLYER.pdf (one US Letter page) from FLYER.md, flyer.css and flyer_tabs.html.
# Needs pandoc and Google Chrome. Check the page count it prints: it must be 1.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
html="$here/FLYER.html"

pandoc "$here/FLYER.md" --standalone --section-divs --embed-resources \
  --metadata title="Paid ASL video review" --metadata pagetitle="Paid ASL video review" \
  --variable title= \
  --css "$here/flyer.css" --include-after-body "$here/flyer_tabs.html" \
  -o "$html"
# pandoc's default template adds its own title block and margins; remove them.
python3 - "$html" <<'EOF'
import re, sys
p = sys.argv[1]
t = open(p, encoding="utf-8").read()
t = re.sub(r'<header id="title-block-header">.*?</header>', '', t, flags=re.S)
t = t.replace("max-width: 36em;", "max-width: none;").replace("padding: 50px;", "padding: 0;")
open(p, "w", encoding="utf-8").write(t)
EOF

"$chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$here/FLYER.pdf" "file://$html" 2>/dev/null
rm -f "$html"
pages=$(python3 -c "import re,sys; d=open(sys.argv[1],'rb').read(); print(len(re.findall(rb'/Type\s*/Page[^s]', d)))" "$here/FLYER.pdf")
echo "FLYER.pdf written: $pages page(s)"
[ "$pages" = "1" ] || { echo "Flyer runs over one page: shorten FLYER.md or reduce font-size in flyer.css" >&2; exit 1; }
