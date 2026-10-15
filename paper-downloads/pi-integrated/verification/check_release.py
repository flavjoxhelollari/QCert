"""Read-only numerical, PDF, and LaTeX checks for the delivered paper."""
from pathlib import Path
import json,re,subprocess
import numpy as np
import pandas as pd
import fitz
from scipy.stats import binom

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'figure_data'
tex=(ROOT/'main_paper.tex').read_text();report={}
assert r'\norm{A(O)-x}_2\le\epsilon^*(O)' not in tex
assert r'\Return \textsc{Abstain}' in tex
assert r'\Pr(E_{\rm fail})' in tex
assert 'positive-radius issuance' in tex
labels=re.findall(r'\\label\{([^}]+)\}',tex);assert len(labels)==len(set(labels))
assert set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',tex))<=set(labels)
bib=(ROOT/'references.bib').read_text()
keys=set(re.findall(r'@\w+\{([^,]+),',bib))
cites={k for x in re.findall(r'\\cite\{([^}]+)\}',tex) for k in x.split(',')}
assert cites<=keys and 'croce2020reliable' in keys

# Reproduce every new ACR number from the same archived observations.
q=4;N=4096;delta=.05
sv=np.sqrt(q)*np.sqrt(2*np.log(4*q/delta)/N)
sm=np.sqrt(q)*np.sqrt(2*np.log(4/delta)/N)
d=pd.read_csv(DATA/'stage1_certificates.csv',float_precision='round_trip')
assert np.allclose(d.diag_s_x,sv) and np.allclose(d.diag_s_test,sv)
old=d.r_online__pure_pairwise/2
new=np.where(old>0,old+2*(sv-sm)/d.diag_K_in_general,0)
acr={}
for task,old_expected,new_expected in [('mnist_3v8',.035180688321526356,.038117054416917706),('fashion_sn_ab',.06291461547435753,.06600431451989063)]:
    mask=d.task==task
    a=float(np.mean(old[mask]*d.loc[mask,'correct_online']))
    b=float(np.mean(new[mask]*d.loc[mask,'correct_online']))
    assert np.isclose(a,old_expected,rtol=0,atol=1e-13) and np.isclose(b,new_expected,rtol=0,atol=1e-13)
    acr[task]={'old':a,'new':b,'relative_increase_percent':100*(b/a-1)}
nt=int(np.ceil(2*q*np.log(4/delta)/(2*sv-sm)**2));assert nt==2444
report['same_observation_reanalysis']={'vector_pad':sv,'scalar_pad':sm,'acr':acr,'sufficient_future_shots':nt,'future_shot_saving_percent':100*(1-nt/N)}

# An exact same-input example exposes the former zero-radius error.
p=.55;delta=.05;N=1
pad=np.sqrt(2*np.log(4/delta)/N)
assert max(1-2*pad,0)==0 and 2*p*(1-p)>delta
# With abstention, exact same-input issuance-and-failure is bounded, not
# failure conditional on issuance. Enumerate Bernoulli shots independently.
cases=[]
for n in [1,16,64,256]:
    pad=np.sqrt(2*np.log(4/delta)/n);k=np.arange(n+1);observed=2*k/n-1
    for probability in [.01,.1,.3,.5,.7,.9,.99]:
        mass=binom.pmf(k,n,probability)
        issued_positive=float(mass[observed>2*pad].sum())
        issued_negative=float(mass[observed<-2*pad].sum())
        test_negative=float(mass[observed<0].sum())
        # Deterministic tie rule favors positive/reference class 0.
        joint=issued_positive*test_negative+issued_negative*(1-test_negative)
        assert joint<=delta+1e-12
        cases.append(joint)
report['semantics_checks']={'old_zero_radius_example_failure':2*p*(1-p),
    'new_exact_same_input_cases':len(cases),'largest_joint_issuance_and_failure':max(cases)}

pixel=[]
for name in ['mnist_3v8_s0_p711','fashion_sn_ab_s2_p555']:
    r=json.loads((DATA/f'{name}_hardware_pixel_lift.json').read_text())
    with np.load(DATA/f'{name}_hardware_pixel_lift.npz') as a:
        for key in ['clean','certified_interior','attack']:
            assert a[key].min()>=0 and a[key].max()<=1
        cleanerr=np.linalg.norm(a['components']@(a['clean']-a['mean'])-a['pca_clean'])
        attackerr=np.linalg.norm(a['components']@(a['attack']-a['mean'])-a['pca_attack'])
        assert attackerr<1e-9 and np.isclose(cleanerr,r['clean_lift']['pca_residual_l2'],atol=1e-12)
        distance=np.linalg.norm(a['attack']-a['clean'])
        assert np.isclose(distance,r['pixel_distance'],atol=1e-12)
        assert np.linalg.norm(a['certified_interior']-a['clean'])<r['expected_pixel_lower_bound']
        assert r['transported_attack_margin_upper']<0
    pixel.append({'case':name,'distance':distance,'pca_attack_reprojection_error':attackerr,'expected_pixel_lower':r['expected_pixel_lower_bound']})
report['pixel_realizations']=pixel

a=pd.read_csv(DATA/'attack_figure_data.csv',float_precision='round_trip')
counts=[int((h.clean_correct&np.isfinite(h.U_ensemble)).sum()) for _,h in a.groupby('level')]
assert counts==[3069,3078,3080]
report['attack_counts']=counts

assets=set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\s*\{([^}]+)\}',tex))
assets={s for s in assets if (ROOT/s).exists()}
type3=[]
for name in sorted(assets):
    assert name.endswith('.pdf')
    d=fitz.open(ROOT/name);assert len(d)==1
    for p in d:
        type3 += [(name,f[3]) for f in p.get_fonts(full=True) if f[2]=='Type3']
assert not type3,type3
paper=fitz.open(ROOT/'main_paper.pdf')
assert not [(i+1,f[3]) for i,p in enumerate(paper) for f in p.get_fonts(full=True) if f[2]=='Type3']
text=subprocess.run(['pdftotext',str(ROOT/'main_paper.pdf'),'-'],capture_output=True,text=True,check=True).stdout
text=text.replace('\f','\n')
assert '[?]' not in text and '??' not in text
numbers=[int(v) for v in re.findall(r'(?m)^Fig\.[ \t]*(\d+)\.[ \t]+\S',text)]
assert len(numbers)==len(set(numbers)),numbers
assert sorted(numbers)==list(range(1,max(numbers)+1)),numbers
log=(ROOT/'main_paper.log').read_text(errors='replace')
assert 'Overfull' not in log
assert 'undefined on input line' not in log and 'There were undefined references' not in log
report['production']={'pages':len(paper),'figure_caption_numbers':numbers,
 'cited_figure_pdfs':len(assets),'type3_fonts':0,'overfull_boxes':0,
 'unresolved_references':0,'duplicate_extracted_figure_captions':0}
report['audit_scope']={'independent_cudaq_cases_verified':11,'cases_expected':12,
 'missing_case':'fashion_sn_ab_s2_marrakesh_proxy','missing_rows':1000,
 'missing_found_counterexamples':221,'repair_executed':False,
 'reason':'Original trained checkpoints are not present in the uploaded archive.'}
(ROOT/'verification/release_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
