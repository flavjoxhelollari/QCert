"""Check retained science, table values, equation links, provenance and figure payloads."""
from pathlib import Path
import re,json,hashlib
import numpy as np
import pandas as pd
import fitz
R=Path(__file__).resolve().parents[1]
old=(R/'baselines/latest_before.tex').read_text();new=(R/'main_paper.tex').read_text()
flat=lambda x:re.sub(r'\s+','',x)
uncomment=lambda x:re.sub(r'(?m)(?<!\\)%.*$','',x)
report={}
for kind in ['definition','problem','assumption','lemma','proposition','theorem','corollary','proof']:
 pat=r'\\begin\{'+kind+r'\}.*?\\end\{'+kind+r'\}'
 a,b=re.findall(pat,old,re.S),re.findall(pat,new,re.S)
 assert sorted(map(flat,a))==sorted(map(flat,b)),kind
 report[kind+'_environments_retained_unchanged']=len(a)
def envs(source,kind):
 return {re.search(r'\\label\{([^}]+)\}',m[0])[1]:m[0] for m in re.finditer(r'\\begin\{'+kind+r'\}.*?\\end\{'+kind+r'\}',source,re.S)}
a,b=envs(old,'table'),envs(new,'table');assert a.keys()==b.keys() and len(a)==10
assert all(flat(a[key])==flat(b[key]) for key in a)
report['unchanged_tables']=len(a)

# Most proofs use inline Proof paragraphs, so compare the complete framework
# and proof appendix, beyond explicit theorem/proof environments.
def segment(source,start,end):
 i=source.index(start);return source[i:source.index(end,i)]
a=segment(old,r'\section{Certification Framework}',r'\section{Experimental Methodology}')
b=segment(new,r'\section{Certification Framework}',r'\section{Experimental Methodology}')
direct_old=segment(a,r'\subsection{\PIheading{Direct certification of the declared structured model}}',r'\subsection{\PIheading{Device-measured online certificate}}')
assert flat(a.replace(direct_old,''))==flat(b)
a=segment(old,r'\section{\PIheading{Proofs}}',r'\section{Validation and Reproducibility Details}')
b=segment(new,r'\section{\PIheading{Proofs}}',r'\section{Validation and Reproducibility Details}')
direct_new=segment(b,r'\subsection{Direct certification of the declared structured model}',r'\subsection{Structured-model corollaries}')
assert flat(a)==flat(b.replace(direct_new,''))
report['complete_framework_unchanged_except_documented_relocation']=True
report['complete_proof_appendix_unchanged_except_documented_relocation']=True

a,b=envs(old,'figure'),envs(new,'figure');assert a.keys()==b.keys() and len(a)==20
report['retained_figure_labels']=len(a)
report['duplicate_sandwich_panel_removed']=('IBM_confirmed_empirical_sandwich.pdf' not in new)
labels=lambda s:re.findall(r'\\label\{([^}]+)\}',uncomment(s))
assert set(labels(old))<=set(labels(new)) and len(labels(new))==len(set(labels(new)))
assert set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',uncomment(new)))<=set(labels(new))
refs={k:{'number':n,'page':int(p),'anchor':anchor} for k,n,p,anchor in re.findall(r'\\newlabel\{(eq:[^}]+)\}\{\{([^}]+)\}\{(\d+)\}\{.*\}\{([^}]+)\}\{\}\}$',(R/'main_paper.aux').read_text(),re.M)}
assert refs.keys()=={key for key in labels(new) if key.startswith('eq:')}
assert all(re.fullmatch(r'\d+',v['number']) and v['anchor'].startswith('equation.') for v in refs.values())
report['numbered_equation_labels']=len(refs)
assert r'\acmJournal{TIST}' in new and r'\ccsdesc[500]{Computing methodologies~Machine learning}' in new
assert 'li.tao@cityu.edu.hk' in new and 'li.tao@city.edu.hk' not in new
assert r'\usepackage{float}' in new and '[H]' not in new
assert 'TODO' not in new and 'Before submission, add' not in new
assert r'\section*{Data and code availability}' in new and r'\begin{acks}' in new
paper=fitz.open(R/'main_paper.pdf');text='\n'.join(p.get_text() for p in paper)
normalized=re.sub(r'\s+','',text)
for string in ['3efdf5f5260745d7a8199dfda6b462790a1a23c962fc6e4b4661c7adc550f387','dau2rc3ojkfs738rf7p0','dau2vbrojkfs738rfdvg','db2m4au8v0ts73c32ve0','li.tao@cityu.edu.hk']:
 assert string in normalized,string
report['identifiers_visible_in_pdf']=True
# Plot values are checked against archived observations, not image appearance.
values=json.loads((R/'verification/redrawn_figure_values.json').read_text())
d=pd.read_csv(R/'figure_data/hardware_scalar_refinement_examples.csv',float_precision='round_trip')
for entry,row in zip(values['balls'],d.itertuples()):
 assert entry['task']==row.task
 assert entry['lower_general']==row.old_lower and entry['upper_attack']==row.upper
 assert np.allclose(entry['clean_margin_interval'],row.clean_normalized_margin+np.array([-row.old_margin_pad,row.old_margin_pad]),rtol=0,atol=1e-15)
 assert np.allclose(entry['attack_margin_interval'],row.attack_normalized_margin+np.array([-row.old_margin_pad,row.old_margin_pad]),rtol=0,atol=1e-15)
s=pd.read_csv(R/'figure_data/stage1_certificates.csv',float_precision='round_trip')
for task,entries in values['hierarchy'].items():
 g=s[s.task==task]
 assert np.isclose(entries['Online general']['mean_acr'],np.mean(g.r_online__pure_pairwise*g.correct_online)/2,rtol=0,atol=1e-15)
 assert np.isclose(entries['Online product (conditional)']['mean_acr'],2*entries['Online general']['mean_acr'],rtol=0,atol=1e-15)
report['redrawn_figure_values_match_archive']=True
# All inherited assets retain their recorded bytes except the two deliberate redraws.
manifest=json.loads((R/'verification/inherited_figure_sha256.json').read_text());redrawn={'figures/IBM_final_ACR_hierarchy.pdf','figures/hardware_balls_and_confirmed_attacks.pdf'}
for path,sha in manifest.items():
 if path not in redrawn:assert hashlib.sha256((R/path).read_bytes()).hexdigest()==sha,path
report['redrawn_figure_assets']=sorted(redrawn)
report['unchanged_inherited_figure_assets']=len(manifest)-len(redrawn)
report['pages']=len(paper)
report['word_count_definition']='See count_words.py; no comparison to another tool\'s reported counts is implied.'
(R/'verification/revision_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
