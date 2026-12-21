"""Load official OPUS splits, audit filtering and fit two training-only BPE models."""
from pathlib import Path
import re, unicodedata, random, json
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as sp
from collections import Counter

def normalize(text):
    return ' '.join(unicodedata.normalize('NFC',text or '').split())

def pairs(cache,split):
    name=split+'-00000-of-00001.parquet'
    file=cache/name
    if not file.exists():
        from huggingface_hub import hf_hub_download
        file=hf_hub_download('Helsinki-NLP/opus-100','en-ur/'+name,repo_type='dataset')
    for batch in pq.ParquetFile(file).iter_batches(4096):
        for row in batch.column(0).to_pylist():
            yield normalize(row['en']),normalize(row['ur'])

def prepare(cache):
    valid,test=[list(pairs(cache,s)) for s in ['validation','test']]
    assert len(test)==len(valid)==2000
    reserved=set(valid+test)
    seen=set()
    stages=['Raw training','Nonempty','Unique pairs','Ratio <= 3','Max 30 words','Urdu script','Held-out pairs excluded']
    count=[0]*len(stages)
    # Reservoir sampling keeps every eligible pair equally likely without retaining all texts.
    rng=random.Random(42)
    train=[]
    for a,b in pairs(cache,'train'):
        count[0]+=1
        if not a or not b: continue
        count[1]+=1
        import hashlib
        key=hashlib.sha256((a+'\0'+b).encode()).digest()
        if key in seen: continue
        seen.add(key)
        count[2]+=1
        x,y=len(a.split()),len(b.split())
        if max(x,y)>3*min(x,y): continue
        count[3]+=1
        if max(x,y)>30: continue
        count[4]+=1
        if not any('\u0600'<=c<='\u06ff' and c.isalpha() for c in b): continue
        count[5]+=1
        if (a,b) in reserved: continue
        count[6]+=1
        if len(train)<50000: train.append((a,b))
        else:
            j=rng.randrange(count[6])
            if j<50000: train[j]=(a,b)
    assert len(set(train))==50000 and not reserved.intersection(train)
    stages.append('Seed 42 sample')
    count.append(len(train))
    audit=[dict(stage=s,before=n,after=m,removed=n-m) for s,n,m in zip(stages,[count[0]]+count,count)]
    return train,valid,test,audit

def fit_bpe(train):
    models=[]
    for j,lang in enumerate(['en','ur']):
        prefix='tokenizers/'+lang
        sp.SentencePieceTrainer.train(sentence_iterator=(row[j] for row in train),
            model_prefix=prefix,model_type='bpe',vocab_size=4000,character_coverage=.9995,
            shuffle_input_sentence=False,num_threads=1,pad_id=0,unk_id=1,bos_id=2,eos_id=3,minloglevel=2)
        models.append(sp.SentencePieceProcessor(model_file=prefix+'.model'))
    return models

def describe(train,test,models):
    stats=[]
    for j,lang in enumerate(['en','ur']):
        freq=Counter(w for p in train for w in p[j].split())
        sizes=np.array([len(p[j].split()) for p in train])
        ids=[i for p in test for i in models[j].encode(p[j])]
        stats.append(dict(language=lang,mean=float(sizes.mean()),median=float(np.median(sizes)),
            minimum=int(sizes.min()),maximum=int(sizes.max()),word_types=len(freq),
            vocabulary=len(models[j]),unknown=ids.count(1),test_pieces=len(ids),
            unknown_pct=100*ids.count(1)/len(ids),frequent=freq.most_common(10)))
    return stats

def encode(rows,models):
    return [(models[0].encode(a)+[3],[2]+models[1].encode(b)+[3]) for a,b in rows]
