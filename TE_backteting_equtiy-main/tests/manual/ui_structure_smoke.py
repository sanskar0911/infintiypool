"""Static DOM structure and inline JS syntax audit (requires lxml and Node).
Run from project root: python tests/manual/ui_structure_smoke.py
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from lxml import html
root=Path(__file__).resolve().parents[2]
document=html.parse(str(root/"src/templates/terminal.html"))
ids=document.xpath('//*[@id]/@id')
assert len(ids)==len(set(ids)), "Duplicate element IDs"
def element(id):
    return document.xpath('//*[@id=$id]',id=id)[0]
def next_element(node):
    nxt=node.getnext()
    while nxt is not None and not isinstance(nxt.tag,str):
        nxt=nxt.getnext()
    return nxt
assert next_element(element("stock-universe-panel")).get("id")=="sg-mode-panel"
assert next_element(element("sg-mode-panel")).get("id")=="ip-screener-root"
assert element("sb-detail").getparent()==element("sb-preview-panel").getparent()
assert "hidden" in element("sb-detail").get("class").split()
assert "hidden" not in element("sb-empty-detail").get("class").split()
generation_panel=element("siggen-generate-btn").xpath('ancestor::div[contains(@class,"section-panel")][1]')[0]
assert next_element(generation_panel).get("id")=="signal-price-panel"
assert element("sg-mode-criteria").get("aria-pressed")=="true"
assert element("sg-mode-strategy").get("aria-pressed")=="false"
assert element("sb-search").get("oninput")=="sbRenderCatalogue()"
assert not any(old in (root/"src/templates/terminal.html").read_text().lower() for old in ("#0f172a","#131c2e","#141f33","#f8fafc")), "Old dark screener palette detected"
with TemporaryDirectory() as tmp:
    for i,script in enumerate(document.xpath("//script[not(@src)]")):
        out=Path(tmp)/f"inline-{i}.js"
        out.write_text(script.text or "")
        subprocess.run(["node","--check",str(out)],check=True)
subprocess.run(["node","--check",str(root/"static/strategy_builder.js")],check=True)
print("PASS: unique IDs, exact stock/method/screener order, chart after generation, light palette, preset explorer layout and JavaScript syntax.")
