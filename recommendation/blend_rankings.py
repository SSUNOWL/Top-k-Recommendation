"""Validate a small rank-fusion experiment before creating another submission."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

import itemknn as core

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments'/'rank_blend'


def blend(a,b,primary_weight,offset):
    """Reciprocal-rank fusion of each model's top 20 (at most 40 candidates)."""
    output=np.empty_like(a)
    rank_score=1/(offset+np.arange(1,21,dtype=np.float64))
    for row in range(len(a)):
        scores={int(item):primary_weight*rank_score[rank] for rank,item in enumerate(a[row])}
        for rank,item in enumerate(b[row]):
            key=int(item)
            scores[key]=scores.get(key,0)+(1-primary_weight)*rank_score[rank]
        output[row]=sorted(scores,key=lambda key:(-scores[key],key))[:20]
    return output


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df,test,shape=core.read_data(core.DEFAULT_DATA)
    degrees=np.bincount(df.user_id,minlength=shape[0])
    selected=json.loads((ROOT/'experiments/itemknn/selected_config.json').read_text())
    ease=json.loads((ROOT/'experiments/ease_v1/ease_results.json').read_text())
    assert ease['train_sha256']==core.sha256(core.DEFAULT_DATA/'train.csv')
    assert ease['test_sha256']==core.sha256(core.DEFAULT_DATA/'test.csv')
    report={'method':'reciprocal rank fusion of top-20 lists',
            'candidate_limit':40,'selection_seed':42,'confirmation_seeds':[2026,3407],
            'primary_model':selected['name'],'secondary_model':'EASE',
            'tuning':[],'confirmation':[],'exported':False}
    best=None
    for seed in [42,2026,3407]:
        x,y,_=core.split(df,shape,seed)
        stage='tuning' if seed==42 else 'confirmation'
        a=np.load(ROOT/f'experiments/itemknn/{stage}/predictions_seed{seed}_{selected["name"]}.npy')
        ease_name=f'ease_val_seed42_lambda{ease["selected_lambda"]:g}.npy' if seed==42 else f'ease_val_seed{seed}.npy'
        b=np.load(ROOT/'experiments/ease_v1'/ease_name)
        core.check_predictions(a,x)
        core.check_predictions(b,x)
        scores_a=core.evaluate(a,y,degrees)
        scores_b=core.evaluate(b,y,degrees)
        configs=[(w,offset) for w in [.25,.5,.75] for offset in [10,60]] if seed==42 else [(best['primary_weight'],best['offset'])]
        for weight,offset in configs:
            predictions=blend(a,b,weight,offset)
            core.check_predictions(predictions,x)
            result={'seed':seed,'primary_weight':weight,'offset':offset,
                    **core.evaluate(predictions,y,degrees),
                    'itemknn_recall':scores_a['recall_at_20'],'ease_recall':scores_b['recall_at_20']}
            report[stage].append(result)
            print(json.dumps(result),flush=True)
            if seed==42 and (best is None or result['recall_at_20']>best['recall_at_20']):
                best=result
        core.save_json(OUT/'results.json',report)
    report['selected']={'primary_weight':best['primary_weight'],'offset':best['offset']}
    improves_all=all(r['recall_at_20']>max(r['itemknn_recall'],r['ease_recall']) for r in report['confirmation'])
    report['improves_both_confirmation_splits']=improves_all
    report['confirmation_mean_recall']=float(np.mean([r['recall_at_20'] for r in report['confirmation']]))
    if improves_all:
        a_file=ROOT/'제출/submission_itemknn_v1.csv'
        b_file=ROOT/'experiments/ease_v1/submission_ease_v1.csv'
        assert core.sha256(b_file)==ease['submission']['sha256']
        a_frame,b_frame=pd.read_csv(a_file),pd.read_csv(b_file)
        assert np.array_equal(a_frame.user_id.to_numpy(),test.user_id.to_numpy())
        assert np.array_equal(b_frame.user_id.to_numpy(),test.user_id.to_numpy())
        a=np.array([list(map(int,s.split())) for s in a_frame.item_id],dtype=np.int32)
        b=np.array([list(map(int,s.split())) for s in b_frame.item_id],dtype=np.int32)
        full=core.matrix(df,shape)
        users=test.user_id.to_numpy()
        core.check_predictions(a,full,users)
        core.check_predictions(b,full,users)
        top=blend(a,b,best['primary_weight'],best['offset'])
        core.check_predictions(top,full,users)
        target=ROOT/'제출/submission_itemknn_ease_v1.csv'
        if target.exists():
            raise FileExistsError(target)
        with target.open('w',encoding='utf-8',newline='') as handle:
            writer=csv.writer(handle)
            writer.writerow(['user_id','item_id'])
            for user,items in zip(users,top):
                writer.writerow([int(user),' '.join(map(str,items))])
        saved=pd.read_csv(target)
        assert saved.columns.tolist()==['user_id','item_id']
        assert np.array_equal(saved.user_id.to_numpy(),users)
        reloaded=np.array([list(map(int,s.split())) for s in saved.item_id],dtype=np.int32)
        assert np.array_equal(reloaded,top)
        core.check_predictions(reloaded,full,users)
        report['exported']=True
        report['submission']={'file_name':target.name,'sha256':core.sha256(target),'rows':len(test),
                              'items_per_user':20,'seen_items':0,'duplicates':0,'submitted_to_kaggle':False}
    core.save_json(OUT/'results.json',report)
    print('FINAL',json.dumps(report),flush=True)


if __name__=='__main__':
    main()
