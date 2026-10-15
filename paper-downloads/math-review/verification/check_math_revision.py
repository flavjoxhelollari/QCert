"""Counterexamples, quantum-bound sanity checks and source-conservation checks.

These deterministic numerical checks supplement, and do not replace, proofs.
No new dataset, attack search or hardware experiment is executed.
"""
from pathlib import Path
import json,re
import numpy as np
from scipy.stats import binom
from scipy.linalg import expm
ROOT=Path(__file__).resolve().parents[1]
old=(ROOT/'uploaded_main_paper.tex').read_text();new=(ROOT/'main_paper.tex').read_text()
report={}
def blocks(s,name):return re.findall(r'\\begin\{'+name+r'\}.*?\\end\{'+name+r'\}',s,re.S)
assert blocks(old,'table\\*?')==blocks(new,'table\\*?')
for name in ['abstract']:
 assert blocks(old,name)==blocks(new,name)
for name in ['Introduction']:
 pattern=r'\\section\{'+name+r'\}(.*?)(?=\\section\{|\\FloatBarrier)'
 assert re.search(pattern,old,re.S)[1]==re.search(pattern,new,re.S)[1]
old_conclusion=re.search(r'\\section\{Conclusion\}(.*?)(?=\\FloatBarrier)',old,re.S)[1]
new_conclusion=re.search(r'\\section\{Conclusion\}(.*?)(?=\\FloatBarrier)',new,re.S)[1]
old_conclusion=old_conclusion.replace(r'$0.047\le\rdev\le0.990$',r'$0.0467\le\rdev\le0.9900$').replace(r'$0.062\le\rdev\le0.804$',r'$0.0616\le\rdev\le0.8044$')
assert old_conclusion==new_conclusion
original_sections=re.findall(r'\\(?:sub)?section\{([^}]+)\}',old)
new_sections=re.findall(r'\\(?:sub)?section\{([^}]+)\}',new)
i=0
for section in new_sections:
 if i<len(original_sections) and section==original_sections[i]:i+=1
assert i==len(original_sections)
assert set(re.findall(r'\\label\{([^}]+)\}',old))<=set(re.findall(r'\\label\{([^}]+)\}',new))
assert r'\norm{A(O)-x}_2\le\epsilon^*(O)' not in new
assert r'\Pr(E_{\rm fail})' in new
assert r'\Return \textsc{Abstain}' in new
report['preservation']={'unchanged_table_blocks':len(blocks(old,'table\\*?')),
 'abstract_and_introduction_unchanged':True,
 'conclusion_prose_preserved_except_outward_rounded_brackets':True,
 'original_section_subsection_order_preserved':True,
 'original_labels_preserved':True}
# Formal interval displays must be outward rounded from the archived values.
import pandas as pd
hardware=pd.read_csv(ROOT/'figure_data/hardware_scalar_refinement_examples.csv')
for row,low,up in zip(hardware.itertuples(),[.0467,.0616],[.9900,.8044]):
 assert low<=row.old_lower and up>=row.upper
report['outward_rounding']={'mnist':[.0467,.9900],'fashion':[.0616,.8044]}
# Old zero-radius assertion can fail even at the exact same input.
p=.55;delta=.05;disagreement=2*p*(1-p)
assert disagreement>.05
report['old_zero_radius_counterexample']={'shots_each':1,'class0_probability':p,
 'same_input_disagreement':disagreement,'claimed_budget':delta}
# Exact Bernoulli enumeration of the corrected same-input joint event.
results=[]
for n in [1,16,64,256]:
 pad=np.sqrt(2*np.log(4/delta)/n);k=np.arange(n+1);obs=2*k/n-1
 for p in [.01,.1,.3,.5,.7,.9,.99]:
  mass=binom.pmf(k,n,p)
  issue0=mass[obs>2*pad].sum();issue1=mass[obs<-2*pad].sum()
  future1=mass[obs<0].sum() # ties favor class 0
  joint=issue0*future1+issue1*(1-future1)
  assert joint<=delta+1e-12
  results.append(float(joint))
report['corrected_same_input_exact_checks']={'cases':len(results),'maximum_joint_error':max(results)}
# Direct-model zero denominator: raw positivity is not pad-adjusted positivity.
raw=.1;pad=.2;c=1.;cA=0.
assert raw>0 and raw-c*pad<0 and cA==0
report['direct_model_edge_case']={'raw_margin':raw,'shot_pad':pad,
 'noise_adjusted_numerator':raw-c*pad,'propagated_head_coefficient':cA,
 'bound_decision':'abstain, not an infinite-radius certificate'}
# Mixed-product rotation sensitivity and arbitrary-state GHZ sharpness.
I=np.eye(2,dtype=complex);X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1.,-1.]).astype(complex)
rng=np.random.default_rng(20415)
def tensor(items):
 a=np.array([[1]],complex)
 for item in items:a=np.kron(a,item)
 return a
def distance(a,b):return np.abs(np.linalg.eigvalsh(a-b)).sum()/2
ratios=[]
for _ in range(100):
 rho=[]
 for i in range(4):
  v=rng.normal(size=3);v=v/np.linalg.norm(v)*rng.uniform(0,1)
  rho.append((I+v[0]*X+v[1]*Y+v[2]*Z)/2)
 rho=tensor(rho);du=rng.normal(scale=.1,size=4);alpha=.7
 U=tensor([expm(-.5j*alpha*t*P) for t,P in zip(du,[X,Y,Z,X])])
 D=distance(rho,U@rho@U.conj().T);bound=abs(alpha)*np.linalg.norm(du)/2
 assert D<=bound+1e-12
 ratios.append(float(D/bound))
psi=np.zeros(16,complex);psi[0]=psi[-1]=1/np.sqrt(2);rho=np.outer(psi,psi.conj())
t=1e-4;U=tensor([expm(-.5j*t*Z)]*4)
D=distance(rho,U@rho@U.conj().T);prod=t;general=2*t
assert D>prod and D<=general+1e-12
report['quantum_sensitivity_sanity_checks']={'mixed_product_cases':len(ratios),
 'max_distance_over_product_bound':max(ratios),
 'ghz_distance':float(D),'product_bound_inapplicable':prod,
 'general_bound':general}
# Reproduce the existing correlation-control headline numbers from its head.
s0=np.pi/2-.2;m0=np.cos(s0)+.02
control={'general_radius':m0/2,'product_radius':m0,
 'true_radius':(np.arccos(-.02)-s0)/2}
assert np.isclose(control['general_radius'],.109335,atol=5e-7,rtol=0)
assert np.isclose(control['product_radius'],.218669,atol=5e-7,rtol=0)
assert np.isclose(control['true_radius'],.110001,atol=5e-7,rtol=0)
report['correlation_control_normalization']=control
(ROOT/'verification/math_revision_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
