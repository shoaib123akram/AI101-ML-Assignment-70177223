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
r=json.loads(Path('../../results/results.json').read_text())
url='https://github.com/shoaib123akram/AI101-ML-Assignment-70177223/tree/main/A3_Dry_Bean_Classification'
title='Task A3: Dry Bean Variety Recognition from Shape Features'
file='../70177223_A3_Report.pdf'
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
    return str(s).replace('%',r'\%').replace('&',r'\&').replace('_',r'\_')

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

def fmt(v): return f'{v:.4f}'
s=r['sizes']
v=r['validation']
t=r['test']
b=r['best']
m=t[b]
p=t['PC'+str(r['chosen'])]
settings=r['settings']
lr,sv,rf,ml=[settings[n] for n in ['LR','SVM','RF','MLP']]
header('THE UNIVERSITY OF LAHORE  |  DEPARTMENT OF INTELLIGENT SYSTEMS  |  AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE',809,7.35,'Times-Bold')
header(title,787,16,'Times-Bold')
header('Shoaib Akram   |   Roll No. 70177223   |   Section C   |   Fall 2026   |   Instructor Dr. Muhammad Awais',770,10)
header(url,755,9,link=True)
column(0,742)
heading('1. Introduction')
paragraph(f"Seed sorters need to distinguish similar varieties without damaging individual beans. We compared four classifiers on image-derived measurements. The multilayer perceptron (MLP) led validation and reached {fmt(m['macro'])} test Macro-F1 using all features.")
heading('2. Problem Statement')
paragraph("Given 16 numerical measurements of one bean, predict one of seven varieties. Frequent classes contribute more to accuracy. Macro-F1 gives each variety equal weight by averaging the seven class F1 scores.")
heading('3. Dataset Used')
paragraph(f"UCI Dry Bean [1] contains measurements from segmented images of individual seeds. The inputs describe size, outline and shape factors. The label records variety. The official ARFF file had {sum(r['missing'].values())} missing entries. Removing {r['duplicates']} repeated rows, all Horoz, left unique feature vectors. No imputation was needed.")
heading('4. Dataset Statistics')
table('Table 1. Records before and after cleaning.',
    [['Variety','Original','Clean','Test']]+[[c['variety'].title(),c['raw'],c['clean'],c['test']] for c in r['counts']]+
    [['Total',s['raw'],s['clean'],s['test']]],[85,60,56,49])
figure('class_distribution','Figure 1. Bombay is the smallest class in the original data.')
paragraph(f"Dermason has {r['counts'][3]['clean']/r['counts'][1]['clean']:.1f} times as many observations as Bombay.")
paragraph(f"Training ANOVA ranked {', '.join(list(r['anova'])[:4])} and MinorAxisLength highest. Area and ConvexArea have Pearson correlation {r['strong'][0][2]:.5f}. The two quantities capture nearly the same size information, motivating the PCA experiment.")
print('Column bottom',y)
column(1,742)
heading('5. Methodology')
sub('5.1 Learning Setting')
paragraph("Multinomial logistic regression (LR) provides a linear baseline. An RBF support vector machine (SVM) models curved boundaries. Random forest (RF) combines decision trees and the MLP learns nonlinear feature combinations. All four use scikit-learn [2].")
sub('5.2 Data Split Approach')
paragraph(f"After deduplication, stratification with seed {r['seed']} allocated 70/15/15 percent to training, validation and testing ({s['train']:,}, {s['validation']:,}, {s['test']:,}). Every pipeline fitted StandardScaler and any PCA on training rows only. ANOVA guided plots only. Validation Macro-F1 selected settings without cross-validation. Each fixed configuration predicted the same test rows once.")
sub('5.3 Parameter Settings')
table('Table 2. Validation search and chosen settings.',
    [['Model','Candidate values','Chosen'],
    ['LR','C = 0.1, 1, 10, 100',lr['C']],
    ['SVM','C = 1, 10, 100',sv['C']],
    ['','gamma = scale, 0.01, 0.1',sv['gamma']],
    ['RF','trees = 100, 200',rf['n_estimators']],
    ['','depth = 12, 18, unlimited',rf['max_depth']],
    ['','split = 2, 4 / leaf = 1, 2',f"{rf['min_samples_split']} / {rf['min_samples_leaf']}"],
    ['MLP','units = 32, 64, 64+32, 32+16',ml['hidden_layer_sizes'][0]],
    ['','alpha = 0.0001, 0.001, 0.01',ml['alpha']],
    ['','rate = 0.001, 0.002, 0.003',ml['learning_rate_init']],
    ['','epoch limit = 400, 500',ml['max_iter']]],[44,154,52])
paragraph(f"LR and SVM used grids. RF and MLP each used four preset combinations listed in the notebook. The ReLU MLP used Adam with batches of {ml['batch_size']}. Training loss plateaued after {r['epochs']} epochs. Validation-based early stopping was off.")
heading('6. Results and Analysis')
sub('6.1 Results')
table('Table 3. Validation Macro-F1 and held-out test scores.',
    [['Model','Val. F1','Accuracy','Macro-F1','Wt. F1']]+
    [[n,fmt(v[n]['macro']),fmt(t[n]['accuracy']),fmt(t[n]['macro']),fmt(t[n]['weighted'])] for n in settings],[44,45,54,57,50])
paragraph(f"The MLP beat SVM by {v[b]['macro']-v['SVM']['macro']:.5f} validation Macro-F1. Its test advantage over LR was only {m['macro']-t['LR']['macro']:.5f}. A single split cannot establish a reliable advantage this small.")
finish(1)
column(0,806)
table('Table 4. Full-feature MLP on held-out beans.',
    [['Variety','Precision','Recall','F1','Count']]+
    [[c.title(),*[fmt(m['report'][c][k]) for k in ['precision','recall','f1-score']],int(m['report'][c]['support'])] for c in r['labels']],[66,53,47,46,38])
figure('confusion_matrix','Figure 2. Full-feature MLP predictions by true variety. Off-diagonal cells count errors.')
sub('6.2 Analysis')
a,d=r['pair']
i,j=r['directions']
q=r['quartiles']
e,f=r['examples'][:2]
paragraph(f"Which varieties are confused? The largest two-way total was {i+j} errors. The network called {i} Dermason beans Sira and {j} Sira beans Dermason. Sira had the lowest recall ({fmt(m['report'][d]['recall'])}).")
paragraph(f"Compactness overlaps. The middle half of training values spans {q['Compactness'][a][0]:.3f} to {q['Compactness'][a][2]:.3f} for Dermason and {q['Compactness'][d][0]:.3f} to {q['Compactness'][d][2]:.3f} for Sira. Median areas differ ({q['Area'][a][1]:,.1f} and {q['Area'][d][1]:,.0f} pixels), yet some beans fall between them.")
paragraph(f"Original row {e['row']} was a large Dermason with area {e['Area']:,.0f}, classified as Sira. Row {f['row']} was a small Sira with area {f['Area']:,.0f}, classified as Dermason. Similar sizes and overlapping shape ranges help explain the errors, though they cannot isolate the network's cause.")
table('Table 5. Test scores at fixed LR regularization.',
    [['Weights','Accuracy','Macro-F1','Wt. F1']]+[[n,fmt(z['accuracy']),fmt(z['macro']),fmt(z['weighted'])] for n,z in zip(['None','Balanced'],r['weight'])],[65,65,65,55])
u,h=r['weight']
paragraph(f"Did balancing help? Accuracy fell by {(u['accuracy']-h['accuracy'])*100:.2f} percentage points and Macro-F1 fell by {u['macro']-h['macro']:.4f}. Bombay already had precision and recall of {u['precision']:.2f} across {int(u['support'])} test cases. Both stayed perfect, leaving no minority gain to offset other errors.")
paragraph("Barbunya, the second smallest class, also saw no change in precision or recall. Class frequency alone therefore gave a poor indication of which beans needed extra attention.")
print('Column bottom',y)
column(1,806)
figure('pca_macro_f1','Figure 3. MLP performance after training-only PCA. The dotted line marks the validation target.')
table('Table 6. PCA scores. Both F1 columns use macro averages.',
    [['PCs','Val. F1','Test F1','Accuracy','Wt. F1']]+
    [[z['k'],fmt(z['validation']),fmt(z['macro']),fmt(z['accuracy']),fmt(z['weighted'])] for z in r['pca']],[36,53,52,60,49])
paragraph(f"How many components suffice? The target was 98% of the best validation Macro-F1 ({fmt(v[b]['macro'])}), or {fmt(r['target'])}. Four components fell short. Eight were the smallest tested choice to pass, retaining {100*v['PC8']['macro']/v[b]['macro']:.2f}% of the reference. Intermediate dimensions were not tested.")
paragraph(f"The eight-component model reached {fmt(p['macro'])} test Macro-F1. Its small gain over the original MLP was observed after selection. PCA preserves variance, so discarding low-variance directions can also erase useful class distinctions. The steep loss at two components illustrates that risk.")
heading('7. Conclusion')
paragraph("The MLP retained competitive performance with half the input dimensions. Weighting did not improve LR, and similar-sized Dermason and Sira beans remain difficult. Repeated stratified splits and a separate harvest would help test whether the small differences persist.")
heading('8. AI Use Disclosure')
disclosure="OpenAI Codex (GPT-6) generated all notebook cells and report sections, ran the experiments locally and drafted the analysis. Automated checks compared saved results with notebook outputs and PDF tables. Student reproduction, independent interpretation and acceptance of responsibility are pending."
paragraph(disclosure)
heading('9. References')
paragraph("[1] M. Koklu and I. A. Ozkan. Dry Bean. UCI Machine Learning Repository, 2020. CC BY 4.0. doi.org/10.24432/C50S4B")
pdf.linkURL('https://doi.org/10.24432/C50S4B',(x,y,x+w,y+45))
paragraph("[2] F. Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830, 2011.")
paragraph("[3] M. Koklu and I. A. Ozkan. Multiclass classification of dry beans using computer vision and machine learning techniques. Computers and Electronics in Agriculture 174, 105507, 2020.")
finish(2)
pdf.save()
Path('report.tex').write_text('\n'.join(tex+[r'\end{document}']),encoding='utf8')
doc=PdfReader(file)
assert len(doc.pages)==2
assert url in [a.get_object()['/A']['/URI'] for a in doc.pages[0]['/Annots']]
