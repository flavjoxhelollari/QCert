from pathlib import Path
import fitz,re,json
ROOT=Path(__file__).resolve().parents[1];report={}
for name in ['main_paper','main_paper_review']:
 d=fitz.open(ROOT/(name+'.pdf'));text='\n'.join(p.get_text() for p in d)
 assert not [(i+1,f[3]) for i,p in enumerate(d) for f in p.get_fonts(full=True) if f[2]=='Type3']
 log=(ROOT/(name+'.log')).read_text(errors='replace')
 assert 'Overfull' not in log
 assert 'There were undefined references' not in log
 assert 'undefined on input line' not in log
 ids=sorted(set(re.findall(r'\bM(\d+):',text)),key=int)
 if name.endswith('review'):assert ids==[str(n) for n in range(1,12)],ids
 else:assert not ids
 report[name]={'pages':len(d),'review_note_ids':ids,'type3_fonts':0,
 'overfull_boxes':0,'unresolved_references_or_citations':0}
(ROOT/'verification/both_pdf_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
