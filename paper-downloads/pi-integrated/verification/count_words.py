"""Comparable TeXcount counts: text + headers + captions, zero weight for maths.

Requires a standard TeXcount installation, or --texcount path/to/texcount.pl.
Counts the same three source files; main includes the abstract. The appendix
count is full minus main, avoiding duplicate preamble/metadata counts.
"""
from pathlib import Path
import argparse,json,re,subprocess,shutil,hashlib,tempfile
R=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--texcount',type=Path);args=ap.parse_args()
exe=['perl',str(args.texcount.resolve())] if args.texcount else [shutil.which('texcount') or 'texcount']
version=subprocess.run(exe+['-version'],capture_output=True,text=True,check=True).stdout.strip()
def count(source):
 with tempfile.TemporaryDirectory(prefix='qcert-wordcount-') as d:
  p=Path(d)/'count.tex';p.write_text(source)
  r=subprocess.run(exe+['-nocol','-sum=1,1,1,0,0,0,0',str(p)],capture_output=True,text=True,check=True)
  m=re.search(r'(?m)^Sum count:\s*(\d+)',r.stdout);assert m,r.stdout
  return int(m[1])
def stats(p):
 s=p.read_text();pre,body=s.split(r'\begin{document}',1)
 main=re.split(r'\\appendi(?:x|ces)\b',s,maxsplit=1)[0]+r'\end{document}'
 start=s.index(r'\section{IBM Marrakesh Hardware Validation}');end=s.index(r'\section{Limitations and Scope}',start)
 full=count(s);main=count(main)
 empty=count(pre+r'\begin{document}\end{document}')
 hardware=count(pre+r'\begin{document}'+s[start:end]+r'\end{document}')-empty
 return {'main_words':main,'appendix_words':full-main,'total_words':full,'hardware_section_words':hardware}
report={'method':__doc__.strip(),'tool_version':version,'weights':'1,1,1,0,0,0,0 (text, headers, captions, header count, float count, inline equations, displayed equations)'}
for name,path in [('pi393',R/'baselines/pi393.tex'),('latest_before',R/'baselines/latest_before.tex'),('revised',R/'main_paper.tex')]:report[name]=stats(path)
a,b=report['latest_before'],report['revised'];report['reduction_vs_latest']={k:{'words_removed':a[k]-b[k],'percent':100*(a[k]-b[k])/a[k]} for k in a}
if args.texcount:report['tool_script_sha256']=hashlib.sha256(args.texcount.read_bytes()).hexdigest()
report['source_url']='https://raw.githubusercontent.com/TeX-Live/texlive-source/trunk/texk/texlive/linked_scripts/texcount/texcount.pl'
(R/'verification/word_counts.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
