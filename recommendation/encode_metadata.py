"""Extract frozen MiniLM features from supplied item metadata, locally or Kaggle.

Only public pretrained weights are downloaded. Competition rows are processed
inside the runtime; no text is sent to an inference service.
"""
import argparse
import hashlib
import html
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL='sentence-transformers/all-MiniLM-L6-v2'
REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def clean(value):
    if isinstance(value,list): value='; '.join(map(str,value))
    return html.unescape(str(value or '')).replace('\xa0',' ').strip()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--max-length',type=int,default=256)
    args=p.parse_args()
    start=time.perf_counter()
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    records={}
    with args.metadata.open(encoding='utf-8') as handle:
        for line in handle:
            row=json.loads(line)
            item=int(row['item_id'])
            assert item not in records
            records[item]=row
    assert sorted(records)==list(range(len(records)))
    texts=[f"Title: {clean(records[i].get('title'))}. Categories: {clean(records[i].get('categories'))}. Features: {clean(records[i].get('features'))}"
           for i in range(len(records))]
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
    model=AutoModel.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False,
                                    use_safetensors=True).to(device).eval()
    for param in model.parameters(): param.requires_grad_(False)
    result=np.empty((len(texts),model.config.hidden_size),dtype=np.float32)
    truncated=0
    batch_size=args.batch_size if device=='cuda' else min(args.batch_size,16)
    # Sort by approximate length solely to reduce padding; write back by item ID.
    order=np.argsort([len(text) for text in texts],kind='stable')
    with torch.inference_mode():
        for lo in range(0,len(texts),batch_size):
            indices=order[lo:lo+batch_size]
            batch=[texts[i] for i in indices]
            raw=tokenizer(batch,truncation=False,add_special_tokens=True,verbose=False)
            truncated+=sum(len(ids)>args.max_length for ids in raw['input_ids'])
            inputs=tokenizer(batch,padding=True,truncation=True,max_length=args.max_length,
                             return_tensors='pt').to(device)
            token_features=model(**inputs).last_hidden_state
            mask=inputs['attention_mask'].unsqueeze(-1).to(token_features.dtype)
            pooled=(token_features*mask).sum(1)/mask.sum(1).clamp(min=1)
            result[indices]=F.normalize(pooled,p=2,dim=1).cpu().numpy()
            if lo % (batch_size*20)==0:
                print('ENCODE',min(lo+batch_size,len(texts)),len(texts),flush=True)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(np.linalg.norm(result,axis=1),1,atol=2e-5)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    target=args.output_dir/'item_minilm.npy'
    np.save(target,result)
    manifest={'model':MODEL,'revision':REVISION,'frozen':True,'device':device,
              'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,
              'fields':['title','categories','features'],'pooling':'attention-mask mean, L2 normalized',
              'max_length':args.max_length,'batch_size':batch_size,'truncated_items':truncated,
              'item_order':'row index equals item_id','shape':list(result.shape),
              'metadata_sha256':sha(args.metadata),'embedding_sha256':sha(target),
              'elapsed_seconds':round(time.perf_counter()-start,3),
              'peak_torch_allocated_gib':torch.cuda.max_memory_allocated()/1024**3 if device=='cuda' else 0}
    (args.output_dir/'embedding_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('COMPLETE',json.dumps(manifest),flush=True)


if __name__=='__main__': main()
