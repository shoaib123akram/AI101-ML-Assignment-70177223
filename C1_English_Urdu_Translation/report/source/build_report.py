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
url='https://github.com/shoaib123akram/AI101-ML-Assignment-70177223/tree/main/C1_English_Urdu_Translation'
title='Task C1: English-to-Urdu Neural Machine Translation'
file='../70177223_C1_Report.pdf'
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



a=r['cleaning_statistics']
h=r['hardware']
p=r['hyperparameters'][0]
en,ur=r['dataset_statistics']
g,b,m=r['model_comparison']
hist=r['training_history']
loss=hist[r['best_epoch']-1]
gap=m['bleu']-g['bleu']
def fmt(x): return f'{x:.2f}'
def band(n): return {z['band']:z for z in r['sentence_length_results'] if z['model']==n}
def row(n): return next(z for z in r['error_counts'] if z['model']==n)
E=row('Greedy')
F=row('Beam4')
header('THE UNIVERSITY OF LAHORE  |  DEPARTMENT OF INTELLIGENT SYSTEMS  |  AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE',809,7.35,'Times-Bold')
header(title,787,14.5,'Times-Bold')
header('Shoaib Akram   |   Roll No. 70177223   |   Section C   |   Fall 2026   |   Instructor Dr. Muhammad Awais',770,10)
header(url,755,9,link=True)
column(0,742)
heading('1. Introduction')

paragraph(f"Translating English into Urdu requires both choosing words and moving the verb. We compared a recurrent model trained on {r['splits'][0]:,} pairs with frozen MarianMT [2]. Marian led the stronger custom decoder by {gap:.2f} BLEU points.")
heading('2. Problem Statement')
paragraph("Generate an Urdu sentence given an English source. We measure corpus sacreBLEU (13a, mixed case, exponential smoothing) and chrF (character orders 1-6, beta 2) against a single reference [3]. Partial character matches can credit inflected forms.")
heading('3. Dataset Used')
paragraph(f"OPUS-100 en-ur [1] combines several parallel corpora, including subtitles. Its dataset card lists the licence as unknown. After NFC and whitespace normalization, we removed {a[1]['removed']} empty pairs, {a[2]['removed']:,} duplicates, {a[3]['removed']:,} pairs above a 3:1 length ratio, {a[4]['removed']:,} with either side over 30 words and {a[5]['removed']:,} without an Arabic-script target letter. No exact held-out pairs remained in training.")
heading('4. Dataset Statistics')
table('Table 1. Training lengths and vocabulary, test unknown rates.',
    [['Measure','English','Urdu'],['Mean words',fmt(en['mean']),fmt(ur['mean'])],
     ['Median words',int(en['median']),int(ur['median'])],
     ['Range in words','1 to 30','1 to 30'],['Word types',en['word_types'],ur['word_types']],
     ['Test UNK (%)',fmt(en['unknown_pct']),fmt(ur['unknown_pct'])]],[111,72,67])
figure('urdu_sentence_lengths','Figure 1. Urdu training lengths before subword segmentation.')
paragraph(f"Of {a[0]['after']:,} training pairs, {a[-2]['after']:,} passed. Reservoir sampling selected {a[-1]['after']:,} with seed {r['seed']}. The UNK rate counts unknown IDs among test pieces before adding special tokens. Script alone cannot verify language or meaning.")
paragraph(f"The longer side averaged {r['ratio']['mean']:.2f} times the shorter side in words. Filtering reduced severe mismatches but also excluded long examples that occur in the test set.")
print(y)
column(1,742)
heading('5. Methodology')
sub('5.1 Learning Setting')
paragraph(f"Each language has a training-only vocabulary of {en['vocabulary']:,} BPE pieces to share subwords across rare forms. An English GRU initializes an Urdu GRU with its last unpadded state. Luong attention [4] scores encoder states by dot product, masks padding and combines context with each decoder state.")
sub('5.2 Data Split Approach')
paragraph(f"We used all {r['splits'][1]:,} validation pairs for checkpoint selection and all {r['splits'][2]:,} official test rows for every system. We preserved {r['heldout']['test']['duplicates']} duplicate test rows. Full teacher forcing used token cross-entropy excluding padding. Frozen MarianMT used its own tokenizer and greedy decoding.")
sub('5.3 Parameter Settings')
table('Table 2. Custom model and local run.',
    [['Setting','Value'],['Embedding / hidden / layers',f"{p['embedding']} / {p['hidden']} / {p['layers']}"],
     ['Trainable parameters',f"{r['parameters']:,}"],['Optimizer / rate / batch',f"Adam / {p['lr']} / {p['batch']}"],
     ['Dropout / clip / patience',f"{p['dropout']} / {p['clip']} / {p['patience']}"],
     ['Epochs / best epoch',f"{len(hist)} / {r['best_epoch']}"],
     ['Training incl. validation',f"{r['training_seconds']/60:.2f} minutes"]],[124,126])
paragraph(f"Local Windows training used an Intel i5-1035G1 CPU ({h['threads']} threads, {h['ram_gib']} GiB RAM, Python {h['python']}). The installed PyTorch CPU build used full precision. The 2 GiB MX230 was idle.")
paragraph("Greedy picks the highest probability. Beam search keeps four paths by cumulative log probability. EOS freezes a path. Final scores divide log probability by ((5 + length)/6) raised to 0.7. Custom generation stops at 64 pieces, Marian at 96.")
heading('6. Results and Analysis')
sub('6.1 Results')
table('Table 3. Corpus quality and elapsed test inference.',
      [['Decoder','BLEU','chrF','Seconds']]+[[z['model'],fmt(z['bleu']),fmt(z['chrf']),fmt(z['seconds'])] for z in [g,b,m]],[82,54,54,60])
paragraph(f"Training and validation losses at the selected epoch were {loss['train']:.3f} and {loss['validation']:.3f}. Timings exclude loading. Marian includes tokenization, while custom inputs were pre-encoded.")
paragraph(f"Beam took {b['seconds']/g['seconds']:.2f} times as long as greedy. Its wider search favored likely sequences even when they omitted content.")
finish(1)
column(0,806)
figure('training_validation_loss','Figure 2. Cross-entropy per target piece across epochs.')
table('Table 4. Corpus BLEU by English whitespace length.',
    [['Words','Pairs','Greedy','Beam 4','Marian']]+[[k,z['n'],fmt(z['bleu']),fmt(band('Beam4')[k]['bleu']),fmt(band('Marian')[k]['bleu'])] for k,z in band('Greedy').items()],[45,42,52,54,57])
sub('6.2 Analysis')
paragraph(f"Model gap. Marian exceeded greedy by {gap:.2f} BLEU and {m['chrf']-g['chrf']:.2f} chrF. Its pretrained Transformer has broader translation experience than this compact GRU. Both use OPUS sources, so overlap is possible. Exposure to specific test pairs remains unverified.")
paragraph(f"Search and length. Beam lost {g['bleu']-b['bleu']:.2f} BLEU and {g['chrf']-b['chrf']:.2f} chrF overall. Both GRU decoders peaked at 11-15 words and declined beyond 30, outside their training range. Marian led in every band, with no steady decline.")
figure('attention_heatmap_1','Figure 3. Greedy attention for the first example in Figure 4.')
paragraph("The English object follows the verb in He created man. The Urdu output places the object before the final verb. Attention peaks on man for the object and its marker. The final verb also attends there, so peaks are imperfect word alignments.")
paragraph("In the second heatmap, the first Urdu name attends most to the English verb rather than the source name. This illustrates why attention alone cannot validate a translation.")
print(y)
column(1,806)
figure('report_examples','Figure 4. High and low overlap examples from the official test.')
paragraph(f"Errors. Greedy repeated adjacent spans in {E['repeat']} outputs, versus {E['unknown']} with unknown markers and {E['latin']} containing Latin strings. Beam cut repetitions to {F['repeat']} but produced {F['short']} outputs under half the reference length, up from {E['short']}. Short answers may omit meaning. These overlapping flags cannot measure grammar or hallucination reliably.")
paragraph("The second greedy example repeats punctuation and drops both clauses. In the Aad example in the notebook, greedy substitutes Pharaoh and beam substitutes Moses. Fluent verb placement can coexist with a false subject. Some references also mislead. The photo credit is paired with a description of a painting that Marian reproduces.")
paragraph("Latin text may denote a legitimate name. Repetition counts also include punctuation. These diagnostics describe surface patterns, not mutually exclusive error classes.")
heading('7. Conclusion')
paragraph("Pretrained Marian gave the strongest overlap. Greedy was faster and more accurate overall than beam for this GRU. A bilingual review of names, agreement and long clauses would help separate translation failures from reference noise.")
heading('8. AI Use Disclosure')
disclosure="OpenAI Codex (GPT-6) generated every notebook cell, module and report section, executed the local experiments and drafted the analysis. Automated checks covered metrics and PDF output. Student reproduction and Urdu review remain pending."
paragraph(disclosure)
heading('9. References')
paragraph("[1] B. Zhang et al. Improving Massively Multilingual Neural Machine Translation and Zero-Shot Translation. ACL, 2020. Helsinki-NLP/opus-100, en-ur.")
paragraph("[2] Helsinki-NLP. opus-mt-en-ur. Hugging Face model card, Apache-2.0.")
paragraph("[3] M. Post. A Call for Clarity in Reporting BLEU Scores. WMT, 2018.")
paragraph("[4] M. Luong et al. Effective Approaches to Attention-based Neural Machine Translation. EMNLP, 2015.")
finish(2)
pdf.save()
Path('report.tex').write_text('\n'.join(tex+[r'\end{document}']),encoding='utf8')
doc=PdfReader(file)
assert len(doc.pages)==2
assert url in [a.get_object()['/A']['/URI'] for a in doc.pages[0]['/Annots']]
