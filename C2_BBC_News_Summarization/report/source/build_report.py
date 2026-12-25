"""Run from any directory. ReportLab writes the PDF and exports a LaTeX edition."""
import os, json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase.pdfmetrics import stringWidth
from PIL import Image
from pypdf import PdfReader

os.chdir(Path(__file__).resolve().parent)
r=json.loads(Path('../../results/results.json').read_text(encoding='utf8'))
url='https://github.com/shoaib123akram/AI101-ML-Assignment-70177223/tree/main/C2_BBC_News_Summarization'
title='Task C2: Abstractive Summarisation of BBC News Articles'
file='../70177223_C2_Report.pdf'
pdf=Canvas(file,pagesize=A4)
pdf.setTitle(title)
pdf.setAuthor('Shoaib Akram')
W,H=A4
margin=39
w=(W-2*margin-16)/2
ink='#162431'
blue='#184d70'
tex=[r"""\documentclass[10pt,a4paper,twocolumn]{article}
\usepackage[margin=13mm,columnsep=5mm]{geometry}
\usepackage{mathptmx,graphicx,booktabs,hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{2pt}
\twocolumn[{\centering"""]

def escape(s):
    return str(s).replace('²',r'$^2$').replace('%',r'\%').replace('&',r'\&').replace('_',r'\_')

def header(text,y,size,font='Times-Roman',link=False):
    pdf.setFillColor(blue if link else ink)
    pdf.setFont(font,size)
    width=stringWidth(text,font,size)
    assert width<W-40
    pdf.drawCentredString(W/2,y,text)
    if link:
        pdf.linkURL(text,((W-width)/2,y-3,(W+width)/2,y+size))
        tex.append(r'\small\url{'+url+r'}\par}]')
    else:
        tex.append((r'\Large\bfseries ' if text==title else r'\normalfont\small ')+escape(text)+r'\par')

def rule(y):
    pdf.setStrokeColor(blue)
    pdf.setLineWidth(.55)
    pdf.line(x,y,x+w,y)

def column(i,top):
    global x,y
    x=margin+i*(w+16)
    y=top

def paragraph(text,kind='body'):
    global y
    font,size,lead={
        'body':('Times-Roman',10,13.1),'heading':('Times-Bold',11,13),
        'sub':('Times-BoldItalic',10,12),'caption':('Times-Italic',9,10.5)
    }[kind]
    p=Paragraph(text,ParagraphStyle('text',fontName=font,fontSize=size,leading=lead,
                textColor=blue if kind=='heading' else ink,alignment=4 if kind=='body' else 0))
    y-=p.wrap(w,800)[1]
    p.drawOn(pdf,x,y)
    y-=7
    prefix={'heading':r'\bfseries ','sub':r'\itshape\bfseries ','caption':r'\footnotesize\itshape ','body':''}
    tex.append('{'+prefix[kind]+escape(text)+r'\par}')

def heading(t): paragraph(t,'heading')
def sub(t): paragraph(t,'sub')

def table(title,rows,widths,size=9.3):
    global y
    paragraph(title,'caption')
    rule(y)
    tex.append(r'\par\noindent\resizebox{\columnwidth}{!}{\begin{tabular}{'+'l'*len(widths)+r'}\toprule')
    for i,row in enumerate(rows):
        y-=15
        if i%2==0:
            pdf.setFillColor('#ebf2f6')
            pdf.rect(x,y,w,14.5,fill=1,stroke=0)
        font='Times-Roman' if i else 'Times-Bold'
        pdf.setFillColor(ink)
        pdf.setFont(font,size)
        pos=x
        for s,width in zip(row,widths):
            assert stringWidth(str(s),font,size)<width-3,(s,width)
            pdf.drawString(pos+2,y+4,str(s))
            pos+=width
        tex.append(' & '.join(map(escape,row))+r'\\')
    tex.append(r'\bottomrule\end{tabular}}\par')
    rule(y)
    y-=7

def figure(name,caption):
    global y
    path='../../figures/'+name+'.png'
    with Image.open(path) as img:
        h=w*img.height/img.width
    y-=h
    pdf.drawImage(path,x,y,w,h)
    y-=4
    tex.append(r'\includegraphics[width=\columnwidth]{'+path+'}')
    paragraph(caption,'caption')

def finish(page):
    print('Column bottom',y)
    pdf.setFillColor(blue)
    pdf.setFont('Times-Roman',9)
    pdf.drawCentredString(W/2,19,str(page))
    pdf.showPage()



def fmt(x):return f'{x:.2f}'
def item(key,value,field='model'):
    return next(z for z in r[key] if z[field]==value)
h=r['hardware']
audit=r['split_audit']
d={z['measure']:z for z in r['dataset_statistics'] if z['split']=='train'}
lead,gru,t5=r['model_comparison']
models=[lead,gru,t5]
winner=max(models,key=lambda m:m['rougeL'])
g,t=r['model1_training_history'],r['model2_training_history']
a,b=r['hyperparameters']
tr=item('truncation_statistics','test','split')
within,over=[z for z in r['truncation_analysis'] if z['model']=='T5']
gr,tf=[item('repetition_analysis',k) for k in ['GRU','T5']]
cases=r['hallucination_analysis']
counts={k:sum(z['status']==k for z in cases) for k in ['Unsupported','Supported','Uncertain']}
def minutes(history):return sum(z['seconds'] for z in history)/60
header('THE UNIVERSITY OF LAHORE  |  DEPARTMENT OF INTELLIGENT SYSTEMS  |  AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE',809,7.35,'Times-Bold')
header(title,787,14.5,'Times-Bold')
header('Shoaib Akram   |   Roll No. 70177223   |   Section C   |   Fall 2026   |   Instructor Dr. Muhammad Awais',770,10)
header(url,755,9,link=True)
column(0,742)
heading('1. Introduction')


paragraph(f"A BBC summary must tell the reader what happened in one sentence. We compared copying the opening sentence with two generative systems. {winner['model']} had the highest mean ROUGE-L F1 ({fmt(winner['rougeL'])}). We also checked factual support against complete articles.")
heading('2. Problem Statement')
paragraph("Given an article, produce a concise account of its main event. We report stemmed unigram, bigram and longest common subsequence overlap as ROUGE-1, ROUGE-2 and ROUGE-L [3]. Each score is mean article-level F1 on a 0-100 scale. Overlap cannot establish factual accuracy.")
heading('3. Dataset Used')
paragraph(f"XSum pairs BBC articles with journalist-written summaries [1]. The EdinburghNLP dataset card lists the licence as unknown. We normalized whitespace and excluded empty pairs. Duplicate checks ignored case and retained the first occurrence in train, validation, test order. Identical summaries alone were allowed. We sampled eligible articles uniformly with seed {r['seed']} in each official split.")
heading('4. Dataset Statistics')
table('Table 1. Official rows and selected articles.',
      [['Split','Original','Eligible','Sample']]+[[z['split'].title(),f"{z['rows']:,}",f"{z['eligible']:,}",f"{z['selected']:,}"] for z in audit],[72,62,60,56])
table('Table 2. Training lengths in word and punctuation tokens.',
      [['Field','Mean','Median','95th pct.']]+[[k.title(),fmt(d[k]['mean']),int(d[k]['median']),int(d[k]['p95'])] for k in ['article','summary']],[76,60,54,60])
figure('summary_length_distribution','Figure 1. Reference lengths in the training sample.')
paragraph(f"Articles averaged {fmt(d['ratio']['mean'])} times the length of their summaries. On average, {fmt(d['novel']['mean'])}% of summary bigram occurrences were absent from the corresponding article.")
print(y)
column(1,742)
heading('5. Methodology')
sub('5.1 Learning Setting')
paragraph(f"Lead-1 extracted the first sentence using pySBD. We trained a GRU encoder and decoder from scratch with Luong dot-product attention. A training-only vocabulary retained {r['vocab_size']:,} entries from {r['word_types']:,} token types. Each decoder state attended to unpadded source positions. Full teacher forcing shifted labels by one step. Greedy inference used no repetition penalty.")
paragraph(f"We adapted T5-small [2] with its summarization prefix and tokenizer. We updated {r['t5_parameters']:,} parameters in the last decoder feed-forward sublayer and normalizations. Earlier layers stayed frozen. We cached their teacher-forced activations to avoid repeating the same forward pass.")
sub('5.2 Data Split Approach')
paragraph("For each network we retained the checkpoint with lowest validation token loss. Padding was excluded from cross-entropy. All three systems used identical test IDs and references. We kept only the first generated sentence.")
sub('5.3 Parameter Settings')
table('Table 3. Local training and decoding settings.',
      [['Setting','GRU','T5-small'],['Epochs',len(g),len(t)],['Optimizer',a['optimizer'],b['optimizer']],
      ['Learning rate',a['lr'],b['lr']],['Batch / accumulation',f"{int(a['batch'])} / 1",f"{int(b['batch'])} / {int(b['accumulation'])}"],
      ['Input / output cap','400 / 40','400 / 40'],['Search width','1',int(b['beams'])],
      ['Elapsed minutes',fmt(minutes(g)),fmt(minutes(t)+r['t5_frozen_seconds']/60)]],[109,65,76])
paragraph(f"GRU embeddings and states had {int(a['hidden'])} dimensions with dropout {a['dropout']}, clipping at 1 and patience {int(a['patience'])}. T5 blocked repeated token trigrams with length penalty 1. Training used four CPU threads on a local Intel i5-1035G1, Windows, {h['ram_gib']} GiB RAM. The 2 GiB MX230 was idle.")
heading('6. Results and Analysis')
sub('6.1 Results')
table('Table 4. Held-out ROUGE F1 and mean generated length.',
      [['System','R-1','R-2','R-L','Tokens']]+[[z['model']]+[fmt(z[k]) for k in ['rouge1','rouge2','rougeL','length']] for z in models],[57,46,46,47,54])
finish(1)
column(0,806)
table('Table 5. Mean token loss by epoch. Validation in parentheses.',
      [['Epoch','GRU','T5-small']]+[[i+1]+[f"{z[i]['train']:.3f} ({z[i]['validation']:.3f})" if i<len(z) else '-' for z in [g,t]] for i in range(max(len(g),len(t)))],[48,100,102])
paragraph("Both validation losses fell. The GRU still struggled without gold prefixes. T5 timing includes frozen feature extraction and an overnight interruption in epoch two. Active compute time is unknown.")
sub('6.2 Analysis')
paragraph("Lead-1. Unlike news corpora with a recap in the opening line, XSum often begins with a detail or quotation. The journalist combines facts and paraphrases. The novelty rate in Section 4 explains why copying can miss key phrases even when the opening is accurate.")
figure('truncation_analysis','Figure 2. T5 test scores by full tokenized input length.')
paragraph(f"Input limits. {100*tr['over']:.2f}% of test inputs exceeded 400 T5 tokens. Across the test set, truncation removed {fmt(tr['removed'])} pieces on average ({fmt(tr['removed_pct'])}% of article content). Mean ROUGE-L was {fmt(within['rougeL'])} within the limit and {fmt(over['rougeL'])} above it. These groups differ in article complexity, so the contrast is not a causal estimate.")
paragraph(f"In article {r['tail_examples'][0]['id']}, the reference word aircraft occurs only beyond the cutoff. The model loses direct evidence for the carrier detail.")
paragraph(f"Repetition. GRU outputs repeated word bigrams in {fmt(gr['bigram'])}% of cases and trigrams in {fmt(gr['trigram'])}%. T5 rates were {fmt(tf['bigram'])}% and {fmt(tf['trigram'])}%. Greedy feedback after teacher forcing can amplify an early error. T5 constrains subword trigrams, which need not match our word-level counts.")
figure('rouge_comparison','Figure 3. Mean F1 for each overlap measure.')
print(y)
column(1,806)
paragraph(f"Factual support. We sampled {len(cases)} T5 outputs with seed {r['seed']} and checked each against its full article. The AI-assisted audit found {counts['Unsupported']} unsupported ({100*counts['Unsupported']/len(cases):.1f}% of all cases), {counts['Supported']} with no unsupported claim identified and {counts['Uncertain']} uncertain. Student review is pending for all cases.")
paragraph("T5 called Berdych world number one. The article identifies him as third seed and describes the top player losing to Karlovic. Another output transferred popularity from Sanders to Tinder and generalized one supporter to Dutch millennials.")
paragraph("For the immigration article, T5 retained the finding that the cap had no effect on net migration. The GRU repeated an unknown-word pattern. In the football story, T5 reported the win but omitted Rabin Omar, the focus of the reference.")
sub('Example predictions')
for z in [r['summary_examples'][-1],r['summary_examples'][0]]:
    paragraph(f"Article {z['id']}. T5 generated the following sentence. {z['T5']}")
paragraph("The sample includes low, median and high ROUGE-L examples. These illustrate failure modes. Their frequency cannot be estimated from deliberately selected extremes.")
heading('7. Conclusion')
paragraph("T5 led on all three overlap measures. Its pretrained vocabulary and contextual representations likely helped with names. Its factual errors still warrant source checks. A larger independent audit and a longer-input experiment could test how well these findings generalize.")
heading('8. AI Use Disclosure')
disclosure="OpenAI Codex (GPT-6) generated all notebook cells, modules and report sections, ran local experiments and drafted the factual audit. Automated checks compared the results and PDF tables. Student reproduction and review of all 20 articles remain pending."
paragraph(disclosure)
heading('9. References')
paragraph("[1] S. Narayan, S. B. Cohen and M. Lapata. Don't Give Me the Details, Just the Summary! EMNLP, 2018. huggingface.co/datasets/EdinburghNLP/xsum.")
paragraph("[2] C. Raffel et al. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR, 2020. Google T5-small, Apache-2.0.")
paragraph("[3] C.-Y. Lin. ROUGE: A Package for Automatic Evaluation of Summaries. ACL Workshop, 2004.")
finish(2)
pdf.save()
Path('report.tex').write_text('\n'.join(tex+[r'\end{document}']),encoding='utf8')
doc=PdfReader(file)
assert len(doc.pages)==2
assert url in [a.get_object()['/A']['/URI'] for a in doc.pages[0]['/Annots']]
