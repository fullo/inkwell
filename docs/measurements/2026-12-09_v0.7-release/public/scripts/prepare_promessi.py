# Public text for the 0.7 measurements: I promessi sposi (Alessandro Manzoni), Project Gutenberg ebook 45334, in Italian.
# Downloads the plain-text file (or takes a copy with --file), checks its SHA-256, keeps only the novel between the Gutenberg
# markers (no licence, no introductory essay, no index, no publisher's list) and writes the Introduction and the 38 chapters as UTF-8 with LF.
# usage: python prepare_promessi.py <output folder> [--file pg45334.txt]
import hashlib, os, re, sys, urllib.request
URL = "https://www.gutenberg.org/cache/epub/45334/pg45334.txt"
SHA = "4cdd962f1910a49091b945eff4233798b8c13f74b011cee75a8cccc7467d3612"
out = sys.argv[1]
raw = open(sys.argv[sys.argv.index("--file") + 1], "rb").read() if "--file" in sys.argv else urllib.request.urlopen(URL, timeout=120).read()
if hashlib.sha256(raw).hexdigest() != SHA:
    sys.exit("SHA-256 differs: Project Gutenberg has changed the file since 2026-12-09, the prompts would not be the same")
text = raw.decode("utf-8-sig").replace("\r\n", "\n")
text = re.split(r"^\*\*\* ?END OF.*$", re.split(r"^\*\*\* ?START OF.*$", text, maxsplit=1, flags=re.M)[1], maxsplit=1, flags=re.M)[0]
marks = list(re.finditer(r"^ {10,}(INTRODUZIONE|CAPITOLO (?:PRIMO|[IVXL]+)\.)$", text, flags=re.M))
assert len(marks) == 39, len(marks)
os.makedirs(out, exist_ok=True)
for i, m in enumerate(marks):
    end = marks[i + 1].start() if i < 38 else len(text)
    body = re.sub(r"\n{3,}", "\n\n", text[m.start():end]).strip() + "\n"
    if i == 38:  # the publisher's list of books follows the end of the novel
        body = body[:body.index("FINE.")] + "FINE.\n"
    name = f"{i:02d}.txt"  # 00 is the Introduction, 01-38 the chapters
    open(os.path.join(out, name), "w", encoding="utf-8", newline="\n").write(body)
    print(hashlib.sha256(body.encode()).hexdigest(), name)
