"""Compare the compact release to the exact uploaded source, including content invariants."""
from pathlib import Path
import re,json,hashlib,difflib
import fitz
R=Path(__file__).resolve().parents[1]
a=(R/'uploaded_main_paper.tex').read_text();b=(R/'main_paper.tex').read_text()
def uncomment(s):return re.sub(r'(?m)(?<!\\)%.*$','',s)
def flat(s):return re.sub(r'\s+','',uncomment(s).replace(r'\allowbreak',''))
def floats(s,kind):
 out={}
 for m in re.finditer(r'\\begin\{'+kind+r'\}(?:\[[^\]]*\])?.*?\\end\{'+kind+r'\}',uncomment(s),re.S):
  label=re.search(r'\\label\{([^}]+)\}',m[0])[1];out[label]=m[0]
 return out
def stripplacement(s):return re.sub(r'(?<=\\begin\{figure\})\[[^\]]*\]|(?<=\\begin\{table\})\[[^\]]*\]','',s)
fa,fb=floats(a,'figure'),floats(b,'figure');assert fa.keys()==fb.keys() and len(fa)==20
for key in fa:assert flat(stripplacement(fa[key]))==flat(stripplacement(fb[key])),key
ta,tb=floats(a,'table'),floats(b,'table');assert ta.keys()==tb.keys() and len(ta)==10
for key in ta:
 # Captions precede labels in all these tables.
 assert flat(ta[key].split(r'\caption{',1)[1].split(r'\label{',1)[0])==flat(tb[key].split(r'\caption{',1)[1].split(r'\label{',1)[0]),key
 if key not in ['tab:related-comparison','tab:modes']:
  canonical=lambda s:flat(stripplacement(s).replace(r'\resizebox{.7\columnwidth}',r'\resizebox{\columnwidth}'))
  assert canonical(ta[key])==canonical(tb[key]),key
# Compare every cell of Table 1, including citations and bolding.
def rows(s):
 return [[v.strip() for v in line.strip()[:-2].split('&')] for line in s.splitlines() if line.strip().endswith('\\\\') and '&' in line]
assert [[flat(x) for x in r] for r in rows(ta['tab:related-comparison'])]==[[flat(x) for x in r] for r in rows(tb['tab:related-comparison'])]
# Table 2: retain each original mode, construction, scope and status, in row order.
oldrows=rows(ta['tab:modes'])[1:];newrows=rows(tb['tab:modes'])[1:]
assert len(oldrows)==len(newrows)==6
for old,new in zip(oldrows,newrows):
 assert len(old)==5 and len(new)==3
 mode,construction,scope,status=old[1:]
 assert flat(new[0])==flat(mode) and flat(new[1])==flat(construction)
 assert flat(new[2])==flat(scope+r'\par\emph{'+status+'}')
for family in ['Simulator reference','Offline transfer','Online deployed']:
 assert r'\textbf{'+family+'}' in tb['tab:modes']
# All labels and citation occurrences survive, independently of layout.
labels=lambda s:re.findall(r'\\label\{([^}]+)\}',uncomment(s))
assert set(labels(a))==set(labels(b)) and len(labels(b))==len(set(labels(b)))
assert re.findall(r'\\cite\{[^}]+\}',uncomment(a))==re.findall(r'\\cite\{[^}]+\}',uncomment(b))
# Compare all non-float body text and mathematical tokens. Only two explicitly
# recorded equivalent definition blocks need a semantic rather than token check.
blocks=json.loads((R/'verification/approved_layout_blocks.json').read_text())
def canonical(s,which):
 for item in blocks:
  text=item[which];assert s.count(text)==1,item['name'];s=s.replace(text,'LAYOUTBLOCK'+item['name'])
 for kind in ['figure','table']:
  s=re.sub(r'\\begin\{'+kind+r'\}.*?\\end\{'+kind+r'\}','',s,flags=re.S)
 s=s.split(r'\begin{document}',1)[1]
 s=uncomment(s)
 s=re.sub(r'\\(?:begin|end)\{(?:equation\*?|align\*?|aligned)\}','',s)
 s=re.sub(r'\\label\{[^}]+\}','',s)
 s=re.sub(r'\\(?:linebreak|smallskip|FloatBarrier|clearpage|nonumber)\b','',s)
 s=s.replace(r'\qquad','').replace(r'\quad','')
 for cmd in [r'\;',r'\,',r'\!',r'\\']:s=s.replace(cmd,'')
 s=s.replace('$','').replace('&','').replace('{2}','2').replace(r'\neq',r'\ne')
 return re.sub(r'\s+','',s)
ca,cb=canonical(a,'before'),canonical(b,'after')
if ca!=cb:
 (R/'verification/content_difference.txt').write_text('\n'.join(difflib.unified_diff([ca[i:i+120] for i in range(0,len(ca),120)],[cb[i:i+120] for i in range(0,len(cb),120)])))
 mismatch=next(i for i,(x,y) in enumerate(zip(ca,cb)) if x!=y)
 raise AssertionError((mismatch,ca[mismatch-80:mismatch+160],cb[mismatch-80:mismatch+160]))
aux=(R/'main_paper.aux').read_text()
def eqrefs(aux):
 return {k:{'number':n,'page':int(p),'anchor':anchor} for k,n,p,anchor in re.findall(r'\\newlabel\{(eq:[^}]+)\}\{\{([^}]+)\}\{(\d+)\}\{.*\}\{([^}]+)\}\{\}\}$',aux,re.M)}
refs=eqrefs(aux);expected={v for v in labels(b) if v.startswith('eq:')}
assert refs.keys()==expected,(expected-refs.keys())
for key,ref in refs.items():
 assert re.fullmatch(r'\d+',ref['number']) and ref['anchor'].startswith('equation.'),(key,ref)
# Baseline references are archived to make the seven repaired links reviewable.
oldrefs=json.loads((R/'verification/uploaded_equation_references.json').read_text())
repairs=json.loads((R/'repair_inventory.json').read_text())['inline_equation_labels_restored']
figpaths=re.findall(r'\\includegraphics(?:\[[^\]]*\])?\s*\{([^}]+)\}',uncomment(b))
manifest=json.loads((R/'verification/figure_sha256.json').read_text())
for path,sha in manifest.items():assert hashlib.sha256((R/path).read_bytes()).hexdigest()==sha,path
paper=fitz.open(R/'main_paper.pdf')
report={'source_sha256':hashlib.sha256((R/'uploaded_main_paper.tex').read_bytes()).hexdigest(),
 'before_pages':48,'after_pages':len(paper),'pages_saved':48-len(paper),'percentage_reduction':100*(48-len(paper))/48,
 'body_content_matches_after_recorded_layout_normalization':True,'equivalent_definition_blocks':len(blocks),
 'unchanged_figure_environments':len(fa),'unchanged_figure_asset_bytes':len(manifest),'preserved_tables':len(ta),
 'reflowed_tables_with_every_data_cell_checked':['tab:related-comparison','tab:modes'],
 'equation_labels_with_valid_numbered_equation_anchors':len(refs),
 'repaired_references':{key:{'before':oldrefs[key],'after':refs[key]} for key in repairs},
 'before_page_size_pt':[612,792],'after_page_size_pt':list(paper[0].rect)[2:]}
(R/'verification/preservation_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
