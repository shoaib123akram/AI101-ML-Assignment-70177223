"""Mean per-article ROUGE F1 on a 0-100 scale."""
import re,time,random
from collections import Counter
from rouge_score.rouge_scorer import RougeScorer
from src.preprocessing import words
import numpy as np
import torch
from src.train import pad
from src.baseline import detokenize

@torch.inference_mode()
def greedy(model,encoded,vocab,device):
    model.eval()
    out=[]
    for i in range(0,len(encoded),32):
        x=pad([z[0] for z in encoded[i:i+32]],device)
        memory,mask,h=model.encode(x)
        token=x.new_full((len(x),1),2)
        done=torch.zeros(len(x),device=device,dtype=torch.bool)
        seq=[]
        for _ in range(40):
            z,h,_=model.decode(token,memory,mask,h)
            scores=model.head(z[:,0])
            scores[:,[0,2]]=-torch.inf
            next_id=scores.argmax(-1).masked_fill(done,3)
            done|=next_id.eq(3)
            seq.append(next_id)
            token=next_id[:,None]
            if done.all():break
        out.extend(detokenize(row,vocab) for row in torch.stack(seq,1).tolist())
    return out

def repeats(s,n):
    w=re.findall(r'\w+',s.lower())
    c=Counter(tuple(w[j:j+n]) for j in range(len(w)-n+1))
    return next((' '.join(k) for k,v in c.items() if v>1),'')

def score(rows,outputs):
    scorer=RougeScorer(['rouge1','rouge2','rougeL'],use_stemmer=True)
    results=[]
    for name,preds in outputs.items():
        assert len(preds)==len(rows)==1000
        for (index,a,s),pred in zip(rows,preds):
            z=scorer.score(s,pred)
            results.append(dict(id=index,model=name,**{k:100*v.fmeasure for k,v in z.items()},
                length=len(words(pred)),bigram=repeats(pred,2),trigram=repeats(pred,3)))
    return results
