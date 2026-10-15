from pathlib import Path
import json,hashlib,shutil,numpy as np,pandas as pd,torch

def repair_cudaq_checks(directory,root,oracle_class):
    from qtcert.model import build_model
    directory,root=Path(directory),Path(root)
    meta=json.loads((directory/'metadata.json').read_text())
    bounds=pd.read_csv(directory/'attack_bounds.csv',float_precision='round_trip')
    bounds=bounds[bounds.level==bounds.level.max()].copy()
    bounds['case']=bounds.task+'_s'+bounds.seed.astype(str)+'_'+bounds.target
    path=directory/'cudaq_endpoint_checks.csv'
    existing=pd.read_csv(path,float_precision='round_trip')
    assert not existing.duplicated(['case','test_index']).any()
    records=existing.to_dict('records');changed=False
    for case,group in bounds.groupby('case'):
        expected=set(group.test_index)
        got=set(existing.loc[existing.case==case,'test_index'])
        assert got<=expected
        if got==expected:continue
        changed=True
        # Recheck the entire incomplete case without rerunning attacks.
        records=[r for r in records if r['case']!=case]
        task=group.task.iloc[0];seed=int(group.seed.iloc[0]);target=group.target.iloc[0]
        checkpoint=root/'checkpoints'/f'{task}__s{seed}__q4_L2__a1.0000.pt'
        hashes=[v for k,v in meta['config']['manifest'].items() if Path(k).name==checkpoint.name]
        assert hashes==[hashlib.sha256(checkpoint.read_bytes()).hexdigest()]
        blob=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model=build_model(blob['config']).double().eval();model.load_state_dict(blob['state']);model.requires_grad_(False)
        gain=np.ones(4) if target=='simulator' else np.asarray(meta['config']['gain'])
        offset=np.zeros(4) if target=='simulator' else np.asarray(meta['config']['offset'])
        ga=torch.tensor(gain,dtype=torch.float64);co=torch.tensor(offset,dtype=torch.float64)
        oracle=oracle_class(model,gain,offset)
        with np.load(directory/f'inputs_{task}.npz') as inp:
            X=inp['X'].copy();Y=inp['y'].copy();indices=inp['test_indices'].copy()
        attacked=X.copy();position={int(v):i for i,v in enumerate(indices)}
        with np.load(directory/f'{case}_level{int(bounds.level.max())}.npz') as endpoints:
            for index,x in zip(endpoints['test_indices'],endpoints['ensemble']):attacked[position[int(index)]]=x
        with torch.no_grad():reference=model.head(model.features(torch.tensor(attacked,dtype=torch.float64))*ga+co).numpy()
        table=group.set_index('test_index')
        for i,(index,x) in enumerate(zip(indices,attacked)):
            logits,_=oracle.evaluate(x);error=float(abs(logits-reference[i]).max())
            found=bool(table.loc[int(index),'clean_correct'] and np.isfinite(table.loc[int(index),'U_ensemble']))
            margin=float(logits[int(Y[i])]-logits[1-int(Y[i])])
            assert np.isfinite(error) and error<=1e-8
            if found:
                assert margin<0
                assert abs(np.linalg.norm(x-X[i])-table.loc[int(index),'U_ensemble'])<1e-9
            records.append(dict(case=case,test_index=int(index),found=found,max_logit_error=error))
        print('Reverified:',case,flush=True)
    result=pd.DataFrame(records)
    joined=result.merge(bounds[['case','test_index','clean_correct','U_ensemble']],on=['case','test_index'],validate='one_to_one')
    assert len(joined)==len(bounds)==len(result)
    assert np.array_equal(joined.found,joined.clean_correct & np.isfinite(joined.U_ensemble))
    assert np.isfinite(result.max_logit_error).all() and result.max_logit_error.max()<=1e-8
    if changed:
        backup=directory/'cudaq_endpoint_checks_original.csv'
        if not backup.exists():shutil.copy2(path,backup)
        result.to_csv(path,index=False,float_format='%.17g')
    print('Coverage PASS:',len(result),'records;',int(result.found.sum()),'verified attacks')
    return result

# Run after the existing experiment cells define CudaProxy, STUDY_DIR, RESULTS_DIR.
import sys
sys.path.insert(0,str(SUITE_DIR))
import cudaq
cudaq.set_target("nvidia", option="fp64")
repaired = repair_cudaq_checks(STUDY_DIR, RESULTS_DIR, CudaProxy)
assert len(repaired) == 12000
assert int(repaired.found.sum()) == 3080
print("All 12 cases covered. Save cudaq_endpoint_checks.csv before updating the paper's audit claim.")
