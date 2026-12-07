"""Independent-device full-start evaluation, active-hand metrics, no assistance."""
from pathlib import Path
import sys,argparse,json,time,copy
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import numpy as np,torch
from protocol import Protocol
from networks import SharedHandActor
from evaluate import execute
from dataset_paths import resolve_directory

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request',type=Path,required=True);a=parser.parse_args();request=json.loads(a.request.read_text())
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    checkpoint=torch.load(request['checkpoint'],map_location='cpu',weights_only=False)
    train_panel=json.loads(Path(request['panel']).read_text())
    data=Path(request.get('data',ROOT/'data_aligned')).expanduser().resolve()
    zs=json.loads((data/'taco_zero_shot.json').read_text())['references']
    directory=Path(request['run_directory'])/'evaluation'/request['label'];directory.mkdir(parents=True,exist_ok=True)
    begin=time.perf_counter();allresults={}
    for scope,panel in [('train',train_panel),('TACO_ZS',[resolve_directory(r['directory'],data) for r in zs])]:
        results=[]
        for rep in range(request['repeat']):
            torch.manual_seed(42+rep);np.random.seed(42+rep)
            for index,path in enumerate(panel):
                p=Protocol(path,'cuda:0');actor=SharedHandActor(p).cuda().eval()
                loaded=actor.load_state_dict(checkpoint['ema'],strict=False)
                if loaded.unexpected_keys or any(not k.startswith('protocol.') for k in loaded.missing_keys):raise ValueError(str(loaded))
                arrays,metrics=execute(p,actor)
                sample=directory/(scope+f'_{rep}_{index}.npz');np.savez_compressed(sample,**arrays)
                results.append({'directory':path,'repeat':rep,'metrics':metrics,'rollout':str(sample)})
                if (index+1)%50==0:print(json.dumps({'scope':scope,'repeat':rep,'completed':index+1,'total':len(panel),'seconds':time.perf_counter()-begin}),flush=True)
        allresults[scope]={'cases':len(panel),'repeats':request['repeat'],'successes':sum(int(r['metrics']['SRMT_reimplemented']) for r in results),
                           'evaluations':len(results),'SRMT':float(np.mean([r['metrics']['SRMT_reimplemented'] for r in results])) if results else None,'results':results}
    report={'checkpoint_counts':checkpoint['counts'],'scope_results':allresults,'seconds':time.perf_counter()-begin,'independent_evaluation_device':True,'paper_SRMT_active_hands_only':True}
    (directory/'metrics.json').write_text(json.dumps(report,indent=2));a.request.with_suffix('.done.json').write_text(json.dumps({'output':str(directory/'metrics.json'),'counts':checkpoint['counts']}));print('EVALUATION_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='scope_results'}),flush=True)
if __name__=='__main__':main()
