"""Corpus metrics and reproducible, limited error indicators."""
import re
from collections import Counter
from sacrebleu.metrics import BLEU, CHRF

def evaluate(test,outputs,times):
    refs=[p[1] for p in test]
    bleu=BLEU(tokenize='13a',smooth_method='exp')
    chrf=CHRF(char_order=6,word_order=0,beta=2)
    summary=[]
    buckets=[]
    errors=[]
    for name,preds in outputs.items():
        assert len(refs)==len(preds)==2000
        summary.append(dict(model=name,n=len(refs),bleu=bleu.corpus_score(preds,[refs]).score,
                            chrf=chrf.corpus_score(preds,[refs]).score,seconds=times[name]))
        for lo,hi in [(1,5),(6,10),(11,15),(16,20),(21,30),(31,10**9)]:
            ids=[i for i,(x,_) in enumerate(test) if lo<=len(x.split())<=hi]
            if ids:
                value=bleu.corpus_score([preds[i] for i in ids],[[refs[i] for i in ids]]).score
                buckets.append(dict(model=name,band=f'{lo}-{hi}' if lo<31 else '31+',n=len(ids),bleu=value))
        for i,p in enumerate(preds):
            x,y=test[i]
            words=p.split()
            repeated=any(words[j:j+k]==words[j+k:j+2*k] for k in (1,2,3) for j in range(len(words)-2*k+1))
            latin=bool(re.search('[a-zA-Z]{2,}',p))
            errors.append(dict(model=name,index=i,latin=int(latin),unknown=int('⁇' in p or '<unk>' in p),
                repeat=int(repeated),short=int(len(words)<.5*len(y.split())),empty=int(not words),
                long=int(len(words)>2*len(y.split())),sentence_chrf=chrf.sentence_score(p,[y]).score))
    return summary,buckets,errors,dict(bleu=str(bleu.get_signature()),chrf=str(chrf.get_signature()))
