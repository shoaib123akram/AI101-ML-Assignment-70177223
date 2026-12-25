"""Parameter-efficient T5 training. Cache the exact frozen prefix of the network."""
import time,random,os,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,T5ForConditionalGeneration
from torch.nn.utils.rnn import pad_sequence
from src.baseline import first

def source(cache):
    return str(cache) if (cache/'model.safetensors').exists() else 'google-t5/t5-small'

def tokenize(rows,tok):
    # Return full lengths too. The prefix and EOS share the 400-piece budget.
    x=tok(['summarize: '+a for _,a,_ in rows],truncation=False,verbose=False)['input_ids']
    y=tok([s for _,_,s in rows],truncation=False,verbose=False)['input_ids']
    return [(a[:399]+[1] if len(a)>400 else a,b[:39]+[1] if len(b)>40 else b,len(a),len(b)) for a,b in zip(x,y)]

def tensors(block,device):
    def pad(j,fill):
        return pad_sequence([torch.tensor(r[j]) for r in block],batch_first=True,padding_value=fill).to(device)
    src=pad(0,0)
    return src,src.ne(0).long(),pad(1,-100)

def atomic(obj,file):
    tmp=file.with_suffix('.partial')
    torch.save(obj,tmp)
    os.replace(tmp,file)

@torch.no_grad()
def cache_states(model,encoded,folder,device):
    # Teacher-forced inputs are fixed. Cache only the non-pad decoder positions
    # immediately BEFORE the trainable final feed-forward layer.
    model.eval()
    output={}
    def capture(module,args):
        output['x']=args[0]
    hook=model.decoder.block[-1].layer[-1].register_forward_pre_hook(capture)
    folder.mkdir(exist_ok=True,parents=True)
    order=sorted(range(len(encoded)),key=lambda j:len(encoded[j][0]))
    paths=[]
    try:
        for start in range(0,len(order),128):
            file=folder/f'{start}.pt'
            paths.append(file)
            if file.exists():continue
            t=time.perf_counter()
            chunks=[]
            for i in range(start,min(start+128,len(order)),8):
                block=[encoded[j] for j in order[i:i+8]]
                x,mask,y=tensors(block,device)
                memory=model.encoder(input_ids=x,attention_mask=mask).last_hidden_state
                model.decoder(input_ids=model._shift_right(y),encoder_hidden_states=memory,
                              encoder_attention_mask=mask,use_cache=False)
                valid=y.ne(-100)
                chunks.append((output.pop('x')[valid].half().cpu(),y[valid].cpu()))
            atomic((chunks,time.perf_counter()-t),file)
    finally:hook.remove()
    return paths

def finetune(cache,samples,device,config):
    path=source(cache)
    tok=AutoTokenizer.from_pretrained(path)
    model=T5ForConditionalGeneration.from_pretrained(path).to(device)
    model.requires_grad_(False)
    tail=model.decoder.block[-1].layer[-1]
    norm=model.decoder.final_layer_norm
    trainable=torch.nn.ModuleList([tail,norm])
    trainable.requires_grad_(True)
    count=sum(p.numel() for p in trainable.parameters())
    print('Trainable T5 parameters',count)
    prefix=cache/'states'
    paths={}
    elapsed=0.
    for split in ['train','validation']:
        encoded=tokenize(samples[split],tok)
        paths[split]=cache_states(model,encoded,prefix/split,device)
        elapsed+=sum(torch.load(f,weights_only=True)[1] for f in paths[split])
    print('Frozen forward seconds',elapsed)
    amp=device.type=='cuda' and torch.cuda.get_device_capability()[0]>=7
    opt=torch.optim.AdamW(trainable.parameters(),lr=config['lr'],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    model.eval()
    history=[]
    best=float('inf')
    resume=cache/'t5_resume.pt'
    if resume.exists():
        saved=torch.load(resume,map_location=device,weights_only=True)
        assert saved['config']==config
        trainable.load_state_dict(saved['tail'])
        opt.load_state_dict(saved['optimizer'])
        history,best=saved['history'],saved['best']
        scaler.load_state_dict(saved['scaler'])
    def run(split,epoch):
        training=split=='train'
        trainable.train(training)
        model.decoder.dropout.train(training)
        files=paths[split].copy()
        rng=random.Random(42+epoch)
        if training:rng.shuffle(files)
        total=ntokens=0
        for file in files:
            chunks,_=torch.load(file,weights_only=True)
            if training:rng.shuffle(chunks)
            for i in range(0,len(chunks),config['accumulation']):
                group=chunks[i:i+config['accumulation']]
                size=sum(len(y) for x,y in group)
                if training:opt.zero_grad(set_to_none=True)
                for x,y in group:
                    with torch.set_grad_enabled(training),torch.autocast(device.type,enabled=amp):
                        hidden=norm(tail(x.to(device,dtype=torch.float32)))
                        logits=model.lm_head(model.decoder.dropout(hidden)*model.model_dim**(-.5))
                        loss=torch.nn.functional.cross_entropy(logits,y.to(device),reduction='sum')
                    if training:scaler.scale(loss/size).backward()
                    total+=loss.item()
                    ntokens+=len(y)
                    del logits,hidden,loss
                if training:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(trainable.parameters(),1.)
                    scaler.step(opt)
                    scaler.update()
        return total/ntokens
    for epoch in range(len(history)+1,config['epochs']+1):
        torch.manual_seed(42+epoch)
        start=time.perf_counter()
        a=run('train',epoch)
        b=run('validation',epoch)
        history.append(dict(epoch=epoch,train=a,validation=b,seconds=time.perf_counter()-start))
        if b<best:
            best=b
            atomic(trainable.state_dict(),cache/'t5_best.pt')
        atomic(dict(tail=trainable.state_dict(),optimizer=opt.state_dict(),config=config,
                    history=history,best=best,scaler=scaler.state_dict()),resume)
        pd.DataFrame(history).to_csv('results/model2_training_history.csv',index=False)
        print(history[-1],flush=True)
    trainable.load_state_dict(torch.load(cache/'t5_best.pt',map_location=device,weights_only=True))
    return model.eval(),tok,history,elapsed,count

@torch.inference_mode()
def generate(model,tok,rows,device,cache):
    data=tokenize(rows,tok)
    order=sorted(range(len(data)),key=lambda j:len(data[j][0]))
    output=['']*len(rows)
    elapsed=0
    for i in range(0,len(order),8):
        indices=order[i:i+8]
        file=cache/f'generation_{i}.pt'
        if file.exists():
            summaries,seconds=torch.load(file,weights_only=True)
        else:
            start=time.perf_counter()
            x,mask,_=tensors([data[j] for j in indices],device)
            ids=model.generate(input_ids=x,attention_mask=mask,max_new_tokens=40,num_beams=4,
                               no_repeat_ngram_size=3,length_penalty=1.,early_stopping=True,do_sample=False)
            summaries=[first(s) for s in tok.batch_decode(ids,skip_special_tokens=True)]
            seconds=time.perf_counter()-start
            atomic((summaries,seconds),file)
        elapsed+=seconds
        for j,s in zip(indices,summaries):output[j]=s
    return output,elapsed
