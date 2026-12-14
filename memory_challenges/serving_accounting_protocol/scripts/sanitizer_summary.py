"""Summary of the sanitizer logs (kernel, tool, errors) with the run's metadata: python sanitizer_summary.py LOGDIR OUT"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import rowmeta  # noqa: E402
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.out"))):
    t = open(f, errors="replace").read()
    m = re.search(r"(ERROR SUMMARY|RACECHECK SUMMARY): (\d+)", t)
    rc = re.findall(r"^rc (\d+)", t, re.M)
    rows.append(dict(run=os.path.basename(f)[:-4], errors=int(m.group(2)) if m else None,
                     exit=int(rc[-1]) if rc else None, summary=m.group(0) if m else None))
json.dump(dict(rows=rows, meta=rowmeta.meta(__file__, argv=sys.argv[1:], extra_files=rowmeta.src_files())),
          open(sys.argv[2], "w"), indent=1)
print(json.dumps(rows, indent=0))
