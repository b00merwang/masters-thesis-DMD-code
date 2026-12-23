"""Recolor a MATLAB dark-theme vector PDF to a light background.
Grays (r=g=b within 0.04) are inverted; the darkest grays (<= 0.2, the
figure/axes backgrounds) become pure white; exact black (user 'k' lines) is kept. Saturated colors are kept."""
import sys, pikepdf

def gray(v, stroke):
    if stroke:
        if v <= 0.02:
            return v                      # black data lines stay black
        if v >= 0.95:
            return 0.8                    # white grid lines become light gray
        return 1 - v
    if v <= 0.2 or v >= 0.95:
        return 1.0                        # dark backgrounds and white page fills -> white
    return 1 - v                          # light text -> dark text

def remap(vals, stroke):
    if len(vals) == 3 and max(vals) - min(vals) < 0.04:
        w = gray(sum(vals) / 3, stroke)
        return [w, w, w]
    if len(vals) == 1:
        return [gray(vals[0], stroke)]
    return vals

def process(obj, pdf, seen):
    if obj.objgen in seen and obj.objgen != (0, 0):
        return
    seen.add(obj.objgen)
    ops = pikepdf.parse_content_stream(obj)
    out = []
    for operands, op in ops:
        o = str(op)
        if o in ('scn', 'SCN', 'sc', 'SC', 'rg', 'RG', 'g', 'G') and operands and \
                all(not isinstance(x, pikepdf.Name) for x in operands):
            vals = [float(x) for x in operands]
            if len(vals) in (1, 3):
                operands = remap(vals, o.isupper())
        out.append((operands, op))
    data = pikepdf.unparse_content_stream(out)
    if isinstance(obj, pikepdf.Page):
        obj.obj.Contents = pdf.make_stream(data)
        res = obj.Resources
    else:
        obj.write(data)
        res = obj.get('/Resources')
    if res is not None and '/XObject' in res:
        for _, x in res.XObject.items():
            if x.get('/Subtype') == '/Form':
                process(x, pdf, seen)

src, dst = sys.argv[1], sys.argv[2]
pdf = pikepdf.open(src, allow_overwriting_input=True)
for page in pdf.pages:
    process(page, pdf, set())
pdf.save(dst)
