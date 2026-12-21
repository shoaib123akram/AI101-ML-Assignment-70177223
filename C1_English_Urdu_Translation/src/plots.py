"""High resolution plots and RTL labels for Urdu."""
from pathlib import Path
import os,re,textwrap
import numpy as np
import pandas as pd
import arabic_reshaper
from bidi.algorithm import get_display
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import seaborn as sns

def rtl(s):
    if not s: return '(empty)'
    return get_display(arabic_reshaper.reshape(s))

def font():
    path=os.environ.get('URDU_FONT','C:/Windows/Fonts/tahoma.ttf')
    return FontProperties(fname=path) if Path(path).exists() else FontProperties(family='DejaVu Sans')

def save(name):
    plt.tight_layout()
    plt.savefig('figures/'+name+'.png',dpi=300,bbox_inches='tight')
    plt.show()
    plt.close('all')

def eda(train,audit,stats):
    lengths=np.array([[len(a.split()),len(b.split())] for a,b in train])
    for j,lang in enumerate(['English','Urdu']):
        plt.figure(figsize=(6,3))
        plt.hist(lengths[:,j],bins=np.arange(.5,31.5),color=['#236684','#ac5542'][j],rwidth=.9)
        plt.xlabel('Whitespace tokens');plt.ylabel('Pairs');plt.title(lang+' training lengths')
        save(lang.lower()+'_sentence_lengths')
    plt.figure(figsize=(5,4))
    plt.hist2d(*lengths.T,bins=np.arange(.5,31.5),cmap='viridis')
    plt.colorbar(label='Pairs');plt.xlabel('English words');plt.ylabel('Urdu words');plt.title('Training pair lengths')
    save('length_comparison')
    fig,ax=plt.subplots(figsize=(8,4))
    d=pd.DataFrame(audit).iloc[::-1]
    ax.bar_label(ax.barh(d.stage,d.after,color='#236684'),padding=3)
    ax.set(xlabel='Pairs retained',title='Training data filters',xlim=(0,d.after.max()*1.2))
    save('dataset_cleaning')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for j,ax in enumerate(axes):
        labels,counts=zip(*stats[j]['frequent'][::-1])
        ax.barh(range(len(labels)),counts,color=['#236684','#ac5542'][j])
        ax.set_yticks(range(len(labels)),[rtl(x) if j else x for x in labels],fontproperties=font())
        ax.set(xlabel='Occurrences',title=['English','Urdu'][j])
    save('vocabulary_analysis')

def charts(history,summary,buckets):
    d=pd.DataFrame(history)
    ax=d.plot(x='epoch',y=['train','validation'],marker='o',figsize=(6,3.4))
    ax.set(xlabel='Epoch',ylabel='Loss per target piece',title='Custom GRU cross-entropy',xticks=d.epoch)
    save('training_validation_loss')
    for name,n in [('model_comparison',3),('decoding_comparison',2)]:
        ax=pd.DataFrame(summary[:n]).set_index('model')[['bleu','chrf']].plot.bar(rot=0,figsize=(6,3.5))
        for bars in ax.containers: ax.bar_label(bars,fmt='%.2f')
        ax.set(title='Official test set',ylabel='Corpus score',xlabel='')
        ax.margins(y=.2)
        save(name)
    d=pd.DataFrame(buckets)
    ax=d.pivot(index='band',columns='model',values='bleu').loc[d.band.unique()].plot(marker='o',figsize=(7,4))
    ax.set(xlabel='English words',ylabel='Corpus BLEU',title='Translation by source length')
    save('bleu_by_sentence_length')

def attention(i,ids,align,models,number):
    tokens,weights=align[i]
    x=[models[0].id_to_piece(t).replace('▁','·') for t in ids[i]]
    y=[rtl(models[1].id_to_piece(t).replace('▁','·')) for t in tokens]
    fig,ax=plt.subplots(figsize=(7,4.2))
    sns.heatmap(weights.numpy(),xticklabels=x,yticklabels=False,cmap='Blues',vmin=0,ax=ax)
    ax.set_yticks(np.arange(len(y))+.5,y,fontproperties=font())
    ax.tick_params(axis='y',rotation=0)
    plt.xticks(rotation=35,ha='right')
    ax.set(title=f'Greedy attention | test row {i}',xlabel='English BPE pieces',ylabel='Generated Urdu pieces')
    save('attention_heatmap_'+str(number))
    return dict(index=i,source=ids[i],output=tokens,weights=weights.tolist())

def examples(rows,name):
    fields=['English','Reference','Greedy','Beam4','Marian']
    lines=[]
    for r in rows:
        for key in fields:
            for j,line in enumerate(textwrap.wrap(r[key] or '(empty)',55)):
                lines.append((str(r['index'])+'  '+key if j==0 else '',line,key=='English'))
    fig,ax=plt.subplots(figsize=(8,len(lines)*.36+.25))
    ax.axis('off')
    for i,(key,line,en) in enumerate(lines):
        y=1-(i+.5)/len(lines)
        if en:ax.axhspan(y-.48/len(lines),y+.48/len(lines),color='#e3eff6')
        ax.text(.01,y,key,fontsize=10,va='center',color='#154568')
        ax.text(.24 if en else .98,y,line if en else rtl(line),ha='left' if en else 'right',
                va='center',fontproperties=font(),fontsize=11 if en else 13)
    save(name)
