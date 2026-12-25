"""Single-layer GRU with Luong dot-product attention."""
import torch
from torch import nn

class Summarizer(nn.Module):
    def __init__(self,src=8000,tgt=8000,h=64,drop=.2):
        super().__init__()
        self.src=nn.Embedding(src,h,padding_idx=0)
        self.tgt=nn.Embedding(tgt,h,padding_idx=0)
        self.enc=nn.GRU(h,h,batch_first=True)
        self.dec=nn.GRU(h,h,batch_first=True)
        self.mix=nn.Linear(2*h,h)
        self.head=nn.Linear(h,tgt)
        self.dropout=nn.Dropout(drop)

    def encode(self,x):
        memory,_=self.enc(self.dropout(self.src(x)))
        mask=x.ne(0)
        # Gather the hidden state at EOS rather than the final padding position.
        last=memory[torch.arange(len(x),device=x.device),mask.sum(1)-1]
        return memory,mask,last.unsqueeze(0).contiguous()

    def decode(self,tokens,memory,mask,state):
        out,state=self.dec(self.dropout(self.tgt(tokens)),state)
        logits=torch.bmm(out,memory.transpose(1,2))
        weights=logits.masked_fill(~mask[:,None,:],float('-inf')).softmax(-1)
        context=torch.bmm(weights,memory)
        mixed=torch.tanh(self.mix(torch.cat([out,context],-1)))
        return self.dropout(mixed),state,weights

    def forward(self,x,y):
        # Full teacher forcing. Project only non-pad targets to save memory.
        hidden,_,_=self.decode(y[:,:-1],*self.encode(x))
        labels=y[:,1:]
        keep=labels.ne(0)
        return self.head(hidden[keep]),labels[keep]
