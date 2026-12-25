"""Audit full official splits before deterministic article-level sampling."""
import re,hashlib,random,json
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path

def normalize(s):
    return ' '.join((s or '').split())

def words(s):
    return re.findall(r"\w+(?:['\u2019-]\w+)*|[^\w\s]",s.lower())

def get_data(cache):
    seen=set()
    samples={}
    audits=[]
    for split,size in [('train',20000),('validation',1000),('test',1000)]:
        file=split+'-00000-of-00001.parquet'
        path=cache/file
        if not path.exists():
            from huggingface_hub import hf_hub_download
            path=hf_hub_download('EdinburghNLP/xsum','data/'+file,repo_type='dataset')
        pf=pq.ParquetFile(path)
        log=dict(split=split,rows=pf.metadata.num_rows,columns=', '.join(pf.schema.names),
                 null_article=0,null_summary=0,blank_article=0,blank_summary=0,
                 duplicate_article=0,duplicate_summary=0,cross_split_article=0,eligible=0,selected=size)
        rng=random.Random(42)
        articles=set()
        summaries=set()
        subset=[]
        for batch in pf.iter_batches(1024):
            for row in batch.to_pylist():
                doc,ref=row['document'],row['summary']
                log['null_article']+=doc is None
                log['null_summary']+=ref is None
                doc,ref=normalize(doc),normalize(ref)
                log['blank_article']+=not doc
                log['blank_summary']+=not ref
                if not doc or not ref:continue
                key=hashlib.sha256(doc.casefold().encode()).digest()
                skey=hashlib.sha256(ref.casefold().encode()).digest()
                log['duplicate_summary']+=skey in summaries
                summaries.add(skey)
                if key in articles:
                    log['duplicate_article']+=1
                    continue
                articles.add(key)
                if key in seen:
                    log['cross_split_article']+=1
                    continue
                log['eligible']+=1
                item=(str(row['id']),doc,ref)
                if len(subset)<size:subset.append(item)
                else:
                    j=rng.randrange(log['eligible'])
                    if j<size:subset[j]=item
        assert len(subset)==size
        seen.update(articles)
        samples[split]=subset
        audits.append(log)
    assert len({a.casefold() for sample in samples.values() for _,a,_ in sample})==22000
    return samples,audits

def bigrams(seq):
    return list(zip(seq,seq[1:]))

def features(article,summary):
    x,y=words(article),words(summary)
    pairs=set(bigrams(x))
    target=bigrams(y)
    return [len(x),len(y),len(x)/max(1,len(y)),100*sum(t not in pairs for t in target)/max(1,len(target))]

def vocabulary(rows):
    freq=Counter()
    for _,a,s in rows:
        freq.update(words(a))
        freq.update(words(s))
    vocab=['<pad>','<unk>','<bos>','<eos>']+[w for w,_ in freq.most_common(7996)]
    Path('tokenizers/vocab.json').write_text(json.dumps(vocab,ensure_ascii=False),encoding='utf8')
    return vocab,len(freq)

def encode(rows,vocab):
    lookup={w:i for i,w in enumerate(vocab)}
    def ids(s,limit):return [lookup.get(w,1) for w in words(s)[:limit]]+[3]
    return [(ids(a,400),[2]+ids(s,39)) for _,a,s in rows]
