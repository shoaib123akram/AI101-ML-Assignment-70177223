"""Batched greedy and width-four search. Preserve source order."""
import time, torch
from src.train import pad

@torch.inference_mode()
def search(model,x,k=1,limit=64):
    memory,mask,h=model.encode(x)
    n=len(x)
    memory=memory.repeat_interleave(k,0)
    mask=mask.repeat_interleave(k,0)
    h=h.repeat_interleave(k,1)
    seq=x.new_full((n,k,1),2)
    scores=memory.new_full((n,k),float('-inf'))
    scores[:,0]=0
    done=x.new_zeros((n,k),dtype=torch.bool)
    weights=[]
    offset=torch.arange(n,device=x.device)[:,None]*k
    for _ in range(limit):
        hidden,state,w=model.decode(seq[:,:,-1].reshape(-1,1),memory,mask,h)
        logp=model.head(hidden[:,0]).log_softmax(-1)
        logp[:,[0,2]]=float('-inf')
        # Finished hypotheses keep their score, with EOS as the only legal transition.
        logp[done.flatten()]=float('-inf')
        logp[done.flatten(),3]=0
        v=logp.shape[-1]
        totals=logp.view(n,k,v)+scores[:,:,None]
        scores,ind=totals.flatten(1).topk(k,dim=1)
        parents=(ind//v+offset).flatten()
        token=ind%v
        h=state.index_select(1,parents)
        previous=seq.flatten(0,1).index_select(0,parents).reshape(n,k,-1)
        seq=torch.cat([previous,token.unsqueeze(-1)],-1)
        done=token.eq(3)
        if k==1: weights.append(w[:,0])
        if done.all(): break
    generated=seq[:,:,1:]
    length=(generated.ne(3).sum(-1)+done.long()).clamp_min(1)
    rank=scores/(((5+length)/6)**.7)
    top=rank.argmax(1)
    ids=generated[torch.arange(n,device=x.device),top].tolist()
    return [row[:row.index(3)] if 3 in row else row for row in ids],torch.stack(weights,1).cpu() if weights else None

@torch.inference_mode()
def custom(model,inputs,tokenizer,k,device):
    start=time.perf_counter()
    preds=[]
    align=[]
    for i in range(0,len(inputs),64):
        block=inputs[i:i+64]
        ids,w=search(model,pad(block,device),k)
        for j,row in enumerate(ids):
            preds.append(tokenizer.decode(row))
            if k==1: align.append((row,w[j,:len(row),:len(block[j])].clone()))
    return preds,time.perf_counter()-start,align

@torch.inference_mode()
def marian(texts,cache,device):
    from transformers import MarianMTModel, MarianTokenizer
    path=str(cache) if (cache/'pytorch_model.bin').is_file() else 'Helsinki-NLP/opus-mt-en-ur'
    tok=MarianTokenizer.from_pretrained(path)
    model=MarianMTModel.from_pretrained(path).to(device).eval()
    start=time.perf_counter()
    preds=['']*len(texts)
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    truncated=0
    for i in range(0,len(texts),24):
        ids=order[i:i+24]
        batch=[texts[j] for j in ids]
        truncated+=sum(len(tok.tokenize(s))>511 for s in batch)
        x=tok(batch,return_tensors='pt',padding=True,truncation=True,max_length=512).to(device)
        outputs=model.generate(**x,num_beams=1,do_sample=False,max_new_tokens=96)
        for j,s in zip(ids,tok.batch_decode(outputs,skip_special_tokens=True)):
            preds[j]=s
    return preds,time.perf_counter()-start,truncated
