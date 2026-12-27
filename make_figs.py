#!/usr/bin/env python3
"""Generate the two README figures for onnx_lean from the README's own table.
fig A: before_after.svg  - schematic of a typical exporter subgraph, before/after
fig B: bench_nodes.svg   - node counts, 60 zoo models, source vs onnx_lean (dot: onnxsim)
"""
import re, html

README = open("README.md").read()

# ---------- parse the bench table ----------
rows = []
for line in README.splitlines():
    m = re.match(r"\| \[([^\]]+)\]\([^)]*\) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", line)
    if not m:
        continue
    name = m.group(1)
    def num(cell):
        mm = re.search(r"\d+", cell.replace(",", ""))
        return int(mm.group()) if mm else None
    src, lean, sim = num(m.group(2)), num(m.group(3)), num(m.group(4))
    if src is None or lean is None:
        continue
    rows.append((name, src, lean, sim))
assert len(rows) == 60, len(rows)
tsrc = sum(r[1] for r in rows); tlean = sum(r[2] for r in rows)
print("parsed 60 rows; totals src=%d lean=%d (README says 37525 / 27887)" % (tsrc, tlean))
assert (tsrc, tlean) == (37525, 27887)

# ---------- figure B: bench chart ----------
rows.sort(key=lambda r: -r[1])
W = 1000; LM = 218; RM = 86; CW = W - LM - RM
maxv = max(r[1] for r in rows)
RH = 17; TOP = 92; H = TOP + RH * len(rows) + 30
def X(v): return LM + CW * v / maxv
s = []
s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">')
s.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
s.append(f'<text x="{LM}" y="30" font-size="17" font-weight="600" fill="#1f2328">Node counts on 60 ONNX Model Zoo models</text>')
s.append(f'<text x="{LM}" y="52" font-size="13" fill="#57606a">total: source {tsrc:,} &#8594; onnx_lean {tlean:,} nodes ({(tlean-tsrc)/tsrc*100:.1f}%)</text>')
s.append(f'<rect x="{LM}" y="62" width="14" height="8" fill="#d0d7de"/><text x="{LM+20}" y="70" font-size="12" fill="#57606a">source</text>')
s.append(f'<rect x="{LM+86}" y="62" width="14" height="8" fill="#1a7f37"/><text x="{LM+106}" y="70" font-size="12" fill="#57606a">onnx_lean</text>')
s.append(f'<circle cx="{LM+196}" cy="66" r="4" fill="#0969da"/><text x="{LM+206}" y="70" font-size="12" fill="#57606a">onnxsim</text>')
for gx in range(0, maxv + 1, 1000):
    s.append(f'<line x1="{X(gx):.0f}" y1="80" x2="{X(gx):.0f}" y2="{TOP + RH*len(rows)}" stroke="#eaeef2"/>')
    s.append(f'<text x="{X(gx):.0f}" y="{TOP + RH*len(rows) + 20}" font-size="11" fill="#8c959f" text-anchor="middle">{gx}</text>')
for i, (name, src, lean, sim) in enumerate(rows):
    y = TOP + i * RH
    s.append(f'<text x="{LM-8}" y="{y+12}" font-size="12" fill="#1f2328" text-anchor="end">{html.escape(name)}</text>')
    s.append(f'<rect x="{LM}" y="{y+3}" width="{X(src)-LM:.0f}" height="10" fill="#d0d7de"/>')
    s.append(f'<rect x="{LM}" y="{y+3}" width="{max(X(lean)-LM,2):.0f}" height="10" fill="#1a7f37"/>')
    s.append(f'<text x="{X(src)+6:.0f}" y="{y+12}" font-size="11" fill="#8c959f">{src}</text>')
    s.append(f'<text x="{X(lean)+6:.0f}" y="{y+12}" font-size="11" font-weight="600" fill="#1a7f37">{lean}</text>' if lean >= src else
             f'<text x="{X(src)+34:.0f}" y="{y+12}" font-size="11" font-weight="600" fill="#1a7f37">{lean}</text>')
    if sim is not None:
        s.append(f'<circle cx="{X(sim):.0f}" cy="{y+8}" r="4" fill="#0969da" stroke="#ffffff" stroke-width="1"/>')
s.append('</svg>')
open("bench_nodes.svg", "w").write("\n".join(s))
print("bench_nodes.svg written", W, "x", H)

# ---------- figure A: before / after schematic ----------
W2, H2 = 1024, 430
def box(x, y, w, label, kind):
    fills = {"io": ("#f6f8fa", "#57606a"), "keep": ("#ffffff", "#57606a"),
             "gone": ("#ffebe9", "#cf222e"), "new": ("#dafbe1", "#1a7f37")}
    f, st = fills[kind]
    return (f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="6" fill="{f}" stroke="{st}" stroke-width="1.4"/>'
            f'<text x="{x+w/2}" y="{y+21}" font-size="13.5" fill="#1f2328" text-anchor="middle">{label}</text>')
def arrow(x1, y, x2):
    return (f'<line x1="{x1}" y1="{y}" x2="{x2-5}" y2="{y}" stroke="#57606a" stroke-width="1.6"/>'
            f'<path d="M {x2-6} {y-4} L {x2} {y} L {x2-6} {y+4}" fill="none" stroke="#57606a" stroke-width="1.6"/>')
def tag(x, y, text, color):
    w = 9.0 * len(text) + 16
    return (f'<rect x="{x}" y="{y}" width="{w:.0f}" height="19" rx="9.5" fill="{color}"/>'
            f'<text x="{x+w/2:.0f}" y="{y+13.5}" font-size="11.5" fill="#ffffff" text-anchor="middle">{text}</text>')
a = []
a.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W2}" height="{H2}" viewBox="0 0 {W2} {H2}" font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">')
a.append(f'<rect width="{W2}" height="{H2}" fill="#ffffff"/>')
# before panel
a.append('<rect x="12" y="12" width="1000" height="212" rx="10" fill="#fafbfc" stroke="#d0d7de"/>')
a.append('<text x="28" y="42" font-size="14" font-weight="600" fill="#57606a">before</text>')
a.append('<rect x="840" y="24" width="112" height="24" rx="12" fill="#cf222e"/><text x="896" y="40" font-size="13" fill="#ffffff" text-anchor="middle">12 nodes</text>')
ops = [("input", "io"), ("Cast", "gone"), ("Cast", "gone"), ("Conv", "keep"), ("BatchNorm", "gone"),
       ("ReLU", "keep"), ("Transpose", "gone"), ("Transpose", "gone"), ("Reshape", "keep"), ("output", "io")]
bw, gap, x0, y1 = 76, 13.5, 71, 66
for i, (lab, kind) in enumerate(ops):
    x = x0 + i * (bw + gap)
    a.append(box(x, y1, bw, lab, kind))
    if i: a.append(arrow(x - gap - 1, y1 + 17, x))
# tags under motifs
tx = x0 + 1 * (bw + gap); a.append(tag(tx + 8, y1 + 46, "castelim", "#cf222e"))
tx = x0 + 4 * (bw + gap); a.append(tag(tx + 2, y1 + 46, "fold-batchnorm", "#cf222e"))
tx = x0 + 6 * (bw + gap); a.append(tag(tx + 4, y1 + 46, "collapse-transposes", "#cf222e"))
# shape chain row
sy = 168
a.append(f'<text x="71" y="{sy-8}" font-size="12.5" fill="#57606a">shape arithmetic:</text>')
chain = ["Shape", "Slice", "Gather", "Unsqueeze"]
cx = 71
for i, lab in enumerate(chain):
    x = cx + i * (bw + gap)
    a.append(box(x, sy, bw, lab, "gone"))
    if i: a.append(arrow(x - gap - 1, sy + 17, x))
a.append(tag(cx + 96, sy + 46, "const-eval", "#cf222e"))
# elbow from Unsqueeze up to Reshape
rx = x0 + 8 * (bw + gap) + bw / 2
ux = cx + 3 * (bw + gap) + bw / 2
a.append(f'<path d="M {ux} {sy} L {ux} {sy-24} L {rx} {sy-24} L {rx} {y1+36}" fill="none" stroke="#cf222e" stroke-width="1.4" stroke-dasharray="4 3"/>')
# middle arrow
a.append('<path d="M 512 232 L 512 258" stroke="#1a7f37" stroke-width="2.4"/><path d="M 506 252 L 512 262 L 518 252" fill="none" stroke="#1a7f37" stroke-width="2.4"/>')
a.append('<text x="528" y="252" font-size="13.5" fill="#1a7f37" font-weight="600">onnx_lean</text>')
# after panel
a.append('<rect x="12" y="272" width="1000" height="146" rx="10" fill="#f6f8fa" stroke="#1a7f37"/>')
a.append('<text x="28" y="302" font-size="14" font-weight="600" fill="#1a7f37">after</text>')
a.append('<rect x="617" y="284" width="112" height="24" rx="12" fill="#1a7f37"/><text x="673" y="300" font-size="13" fill="#ffffff" text-anchor="middle">4 nodes</text>')
ops2 = [("input", "io"), ("Conv", "keep"), ("ReLU", "keep"), ("Reshape", "keep"), ("output", "io")]
x0b = 295
for i, (lab, kind) in enumerate(ops2):
    x = x0b + i * (bw + gap)
    a.append(box(x, 316, bw, lab, kind))
    if i: a.append(arrow(x - gap - 1, 333, x))
rxb = x0b + 3 * (bw + gap) + bw / 2
a.append(box(rxb - bw / 2, 372, bw, "Constant", "new"))
a.append(f'<path d="M {rxb} 372 L {rxb} 354" stroke="#1a7f37" stroke-width="1.6"/><path d="M {rxb-4} 360 L {rxb} 352 L {rxb+4} 360" fill="none" stroke="#1a7f37" stroke-width="1.6"/>')
a.append(f'<text x="{rxb + bw/2 + 10}" y="389" font-size="12.5" fill="#57606a">shape, folded at graph time</text>')
a.append('</svg>')
open("before_after.svg", "w").write("\n".join(a))
print("before_after.svg written", W2, "x", H2)
