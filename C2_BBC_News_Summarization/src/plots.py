import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

def finish(name):
    plt.tight_layout()
    plt.savefig('figures/'+name+'.png',dpi=300,bbox_inches='tight')
    plt.show()
    plt.close('all')

def eda(frame):
    for col,label,file in [('article','Article tokens','article_length_distribution'),
            ('summary','Summary tokens','summary_length_distribution'),
            ('ratio','Article tokens per summary token','compression_ratio'),
            ('novel','Novel summary bigrams (%)','novel_bigrams')]:
        fig,ax=plt.subplots(figsize=(7,3.3))
        ax.hist(frame[col],bins=50,color='#225e80',edgecolor='white')
        ax.set(xlabel=label,ylabel='Articles',title='Training sample | '+label)
        if col in ['article','ratio']:ax.set_yscale('log')
        finish(file)
    plt.figure(figsize=(6,4))
    plt.hexbin(frame.article,frame.summary,bins='log',mincnt=1,cmap='viridis',gridsize=42)
    plt.xlabel('Article tokens')
    plt.ylabel('Summary tokens')
    plt.title('Training length relationship')
    plt.colorbar(label='Articles (log scale)')
    finish('article_vs_summary')

def loss(history,model,file):
    d=pd.DataFrame(history)
    ax=d.plot(x='epoch',y=['train','validation'],marker='o',figsize=(6,3))
    ax.set(xlabel='Epoch',ylabel='Token cross-entropy',xticks=d.epoch,title=model)
    finish(file)

def bar(frame,x,cols,title,file,unit):
    ax=frame.set_index(x)[cols].plot.bar(figsize=(7,3.5),rot=0,color=['#236384','#be5b32','#248475'],width=.75)
    for bars in ax.containers:ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=9)
    ax.set(xlabel='',title=title,ylabel=unit)
    ax.set_ylim(0,max(1,frame[cols].max().max()*1.28))
    if len(cols)==1:ax.legend().remove()
    else:ax.legend(ncol=len(cols),loc='upper center')
    finish(file)
