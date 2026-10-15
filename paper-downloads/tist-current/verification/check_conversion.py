from pathlib import Path
import re,json,importlib.util,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
a=(ROOT/'uploaded_main_paper.tex').read_text();b=(ROOT/'main_paper.tex').read_text()
assert re.findall(r'\\label\{([^}]+)\}',a)==re.findall(r'\\label\{([^}]+)\}',b)
assert re.findall(r'\\(?:sub)?section\{[^\n]+',a)==re.findall(r'\\(?:sub)?section\{[^\n]+',b)
def canonical_body(s,stats):
 s=s[s.index(r'\section{Introduction}'):]
 s=s.replace(stats,'STATISTICS_PARAGRAPH')
 s=re.sub(r'\\Description\{[^}]*\}','',s)
 s=s.replace(r'\leavevmode\par','').replace(r'\linebreak','')
 for n in ['figure','table']:
  s=s.replace('\\begin{'+n+'*}','\\begin{'+n+'}').replace('\\end{'+n+'*}','\\end{'+n+'}')
 s=s.replace('\\onecolumn\n\\appendices',r'\appendix')
 s=re.sub(r'\\bibliographystyle\{[^}]+\}\s*\\bibliography\{references\}','',s)
 for n in ['E4_anchors_fashion_structured','E5_noise_sweep_fashion']:
  s=s.replace(n+'.png',n+'.pdf')
 return re.sub(r'\s+',' ',s).strip()
assert canonical_body(a,(ROOT/'statistics_before.txt').read_text())==canonical_body(b,(ROOT/'statistics_after.txt').read_text()),'Unexpected body change'
assert re.search(r'\\begin\{abstract\}.*?\\end\{abstract\}',a,re.S)[0]==re.search(r'\\begin\{abstract\}.*?\\end\{abstract\}',b,re.S)[0]
# The exact sign-flip minimum and four-test Holm result use the archived implementation.
p=ROOT/'verification/stats_reference.py';spec=importlib.util.spec_from_file_location('stats_reference',p);st=importlib.util.module_from_spec(spec);spec.loader.exec_module(st)
pmin=st.signflip_p(np.linspace(.01,.1,10));assert pmin==2/2**10
holm=st.holm([pmin]*4);assert np.all(holm==.0078125)
report={'source_body_preserved_except_statistics_and_formatting':True,
 'abstract_unchanged':True,'all_labels_and_section_order_preserved':True,
 'table_blocks_preserved':len(re.findall(r'\\begin\{table\*?\}',a)),
 'figure_descriptions_added':len(re.findall(r'\\Description\{',b)),
 'signflip_minimum':pmin,'four_task_holm_value':float(holm[0]),
 'signflip_null':'joint invariance under independent seed-level sign reversals; independent symmetric differences suffice',
 'stats_reference_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(ROOT/'verification/conversion_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
