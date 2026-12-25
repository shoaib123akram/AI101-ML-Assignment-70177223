import random,time,torch,os
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import cross_entropy

def pad(sequences,device):
    return pad_sequence([torch.tensor(x,dtype=torch.long) for x in sequences],batch_first=True).to(device)

def batches(data,size,epoch,device):
    # Sort within shuffled pools to limit wasted padding.
    rng=random.Random(42+epoch)
    ids=list(range(len(data)))
    rng.shuffle(ids)
    groups=[]
    for pos in range(0,len(ids),size*20):
        pool=sorted(ids[pos:pos+size*20],key=lambda i:len(data[i][1]))
        groups.extend(pool[i:i+size] for i in range(0,len(pool),size))
    rng.shuffle(groups)
    for group in groups:
        x,y=zip(*(data[i] for i in group))
        yield pad(x,device),pad(y,device)

def fit(model,train,valid,cache,config,device):
    opt=torch.optim.Adam(model.parameters(),lr=config['lr'])
    path=cache/'resume.pt'
    amp=device.type=='cuda' and torch.cuda.get_device_capability()[0]>=7
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    history=[]
    best=float('inf')
    wait=0
    if path.exists():
        saved=torch.load(path,map_location=device,weights_only=True)
        assert saved['config']==config, 'Use a new cache for a changed experiment'
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        scaler.load_state_dict(saved['scaler'])
        history,best,wait=saved['history'],saved['best'],saved['wait']
    def run(data,training,epoch):
        model.train(training)
        total=tokens=0
        for x,y in batches(data,config['batch'] if training else 8,epoch,device):
            if training: opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training),torch.autocast(device.type,enabled=amp):
                logits,truth=model(x,y)
                loss=cross_entropy(logits,truth,ignore_index=0)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt)
                scaler.update()
            total+=loss.item()*len(truth)
            tokens+=len(truth)
        return total/tokens
    for epoch in range(len(history)+1,config['epochs']+1):
        if wait>=config['patience']: break
        torch.manual_seed(42+epoch)
        start=time.perf_counter()
        train_loss=run(train,True,epoch)
        val_loss=run(valid,False,0)
        history.append(dict(epoch=epoch,train=train_loss,validation=val_loss,seconds=time.perf_counter()-start))
        if val_loss<best:
            best,wait=val_loss,0
            torch.save(model.state_dict(),cache/'best.pt')
        else: wait+=1
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),
                        history=history,best=best,wait=wait,config=config),cache/'pending.pt')
        os.replace(cache/'pending.pt',path)
        pd.DataFrame(history).to_csv('results/model1_training_history.csv',index=False)
        print(history[-1],flush=True)
    model.load_state_dict(torch.load(cache/'best.pt',map_location=device,weights_only=True))
    model.eval()
    return history
