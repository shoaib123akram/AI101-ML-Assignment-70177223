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
url='https://github.com/shoaib123akram/AI101-ML-Assignment-70177223/tree/main/B1_Fake_Job_Postings'
title='Task B1: Detecting Fraudulent Job Postings'
file='../70177223_B1_Report.pdf'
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
b=r['best']
m=r['metrics'][b]
raw,clean,train,val,test=r['splits']
settings={a['model']:a for a in r['trials'] if a['selected'] and a['features']=='combined'}
def weight(n):
    return 'bal.' if settings[n]['params']['class_weight'] else 'none'
def linear(n):
    return str(settings[n]['params']['C'])+' / '+weight(n)
rf=settings['RF']['params']
header('THE UNIVERSITY OF LAHORE  |  DEPARTMENT OF INTELLIGENT SYSTEMS  |  AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE',809,7.35,'Times-Bold')
header(title,787,16,'Times-Bold')
header('Shoaib Akram   |   Roll No. 70177223   |   Section C   |   Fall 2026   |   Instructor Dr. Muhammad Awais',770,10)
header(url,755,9,link=True)
column(0,742)
heading('1. Introduction')
paragraph(f"Job boards need to catch misleading offers while keeping legitimate vacancies visible. We compared three classifiers and tested whether wording adds information beyond form fields. The validation-selected {b} achieved {fmt(m['f1'])} fraud F1 on held-out ads.")
heading('2. Problem Statement')
paragraph("Each advertisement maps to fraud (1) or real (0). We rank ads for review. Precision measures the fraction of alerts that are correct. Recall measures the share of scams found. Fraud F1 balances both. We report PR-AUC as average precision (AP), weighting precision by each increase in recall.")
heading('3. Dataset Used')
paragraph(f"EMSCAD [1] records job-board advertisements with text, metadata and a fraud label. The Kaggle release lists CC0. Of {r['shape'][1]-1} non-target columns, job_id is an identifier and was excluded. After normalizing inputs, we removed {r['conflict']} rows with conflicting labels and {r['removed']-r['conflict']} redundant copies. We retained one record per distinct input.")
heading('4. Dataset Statistics')
table('Table 1. Class balance and stratified partitions.',
      [['Sample','Total','Real','Fraud','Rate']]+[[z['split'].title(),z['n'],z['real'],z['fraud'],f"{100*z['rate']:.2f}%"] for z in r['splits']],
      [67,47,47,44,45])
figure('fraud_rate_company_logo','Figure 1. Training fraud rates by presence of a company logo.')
a,d=r['missing_profile']
length=next(z for z in r['length_statistics'] if z['feature']=='words' and z['stat']=='mean')
paragraph(f"Fraud occurred in {100*d['mean']:.2f}% of ads missing a company profile versus {100*a['mean']:.2f}% with one. Fraudulent ads averaged {length['1']:.0f} words versus {length['0']:.0f} for genuine ads. Missing information can also reflect a short legitimate vacancy.")
stats={a['field']:a for a in r['dataset_statistics']}
paragraph(f"Salary was missing from {stats['salary_range']['missing_pct']:.2f}% of raw postings and department from {stats['department']['missing_pct']:.2f}%. Neither was required for inclusion.")
print(y)
column(1,742)
heading('5. Methodology')
sub('5.1 Learning Setting')
paragraph("Logistic regression (LR) provides a probability baseline. A linear support vector machine (SVM) learns a margin in sparse text space. A random forest (RF) can capture interactions between form fields and phrases [2].")
paragraph(f"Structured inputs include remote work, logo and screening flags, missingness, characters and word counts. We kept only presence for salary and department. Median imputation and standardization handled numeric inputs. Six categorical fields used an unknown marker and one-hot encoding, pooling levels with fewer than 25 training ads.")
paragraph(f"We joined title, profile, description, requirements and benefits, replacing missing text with empty strings. We lowercased text and removed markup and contact patterns. TF-IDF used log term frequency, L2 normalization and unigrams and bigrams in at least three training ads. The final matrix had {r['vocabulary']:,} terms and {r['structured']} structured columns.")
sub('5.2 Data Split Approach')
paragraph(f"With seed {r['seed']}, we stratified 70/15/15 after cleaning. Each encoder, scaler and vocabulary learned from training only. We maximized validation F1 across settings and score cutoffs, breaking ties by AP. We repeated this search for each ablation before scoring test ads once.")
sub('5.3 Parameter Settings')
table('Table 2. Training candidates and validation selections.',
      [['Model','Candidates','Selected'],
       ['LR','C = 0.1, 1, 10 / both weights',linear('LR')],
       ['SVM','C = 0.1, 1, 10 / both weights',linear('SVM')],
       ['RF','trees / depth = 60/30 or 100/all',str(rf['n_estimators'])+'/'+str(rf['max_depth'] or 'all')],
       ['','split / leaf = 4/2 or 2/1',str(rf['min_samples_split'])+'/'+str(rf['min_samples_leaf'])],
       ['','none or balanced',weight('RF')]], [40,145,65],9)
paragraph("Weight options were unweighted or inverse class frequency. RF paired the first tree setting with the first split setting and likewise for the second. SVM thresholds use signed margins. LR and RF use probabilities.")
heading('6. Results and Analysis')
sub('6.1 Results')
def scores(z): return [fmt(z[k]) for k in ['accuracy','precision','recall','f1','ap','roc']]
cols=['Model','Acc.','Prec.','Recall','F1','AP','ROC']
widths=[39,35,35,35,35,35,36]
table('Table 3. Test metrics. ROC denotes area under the ROC curve.',
      [cols]+[[n]+scores(r['metrics'][n]) for n in settings],widths,8.5)
finish(1)
column(0,806)
figure('precision_recall_curve','Figure 2. Held-out precision and recall across score cutoffs.')
figure('confusion_matrix','Figure 3. Test counts at the frozen validation threshold.')
sub('6.2 Analysis')
base=r['baseline']
paragraph(f"Why accuracy misleads. Predicting real for every ad correctly classifies {test['real']:,} of {test['n']:,} test cases ({100*base['accuracy']:.2f}%) but misses all {test['fraud']} scams. Fraud recall and F1 are both zero. The raw real share is {100*(1-raw['rate']):.2f}%.")
default=next(z for z in r['threshold_results'] if z['model']==b and z['mode']=='default')
old=r['confusion_matrices'][b+' default']
new=r['confusion_matrices'][b+' optimized']
paragraph(f"Threshold trade-off. The validation choice was {m['threshold']:.4f} for {b} (validation F1 {fmt(settings[b]['f1'])}, AP {fmt(settings[b]['ap'])}). Moving from {default['threshold']:g} to this cutoff changed test F1 from {fmt(default['f1'])} to {fmt(m['f1'])}. Detected scams changed from {old[1][1]} to {new[1][1]} and false alarms from {old[0][1]} to {new[0][1]}.")
weights={z['weight']:z for z in r['class_weight_comparison'] if z['mode']=='default'}
u,h=weights['None'],weights['balanced']
paragraph(f"Weighting. At fixed LR regularization and cutoff 0.5, balanced weights changed precision from {fmt(u['precision'])} to {fmt(h['precision'])}, recall from {fmt(u['recall'])} to {fmt(h['recall'])} and F1 from {fmt(u['f1'])} to {fmt(h['f1'])}.")
table('Table 4. LR fraud detection at matched regularization.',
      [['Weights','Cutoff','Precision','Recall','F1']]+
      [[z['weight'].title(),fmt(z['threshold']),fmt(z['precision']),fmt(z['recall']),fmt(z['f1'])] for z in r['class_weight_comparison']],
      [58,46,55,47,44])
paragraph("Balancing increased sensitivity at the default cutoff but sent more genuine listings to review. Tuning each cutoff separately narrows that comparison to the operating points chosen on validation.")
print(y)
column(1,806)
table('Table 5. Feature ablation with '+b+' and separate validation cutoffs.',
      [cols]+[[n]+scores(z) for n,z in zip(['Struct.','Text','Both'],r['ablation_results'])],widths,8.5)
a,t,c=r['ablation_results']
paragraph(f"Does combining help? Relative to structured features alone, combined test F1 changed by {c['f1']-a['f1']:+.4f}. Relative to text alone the change was {c['f1']-t['f1']:+.4f}. The combined model ranked ads better by AP but lost precision at its chosen cutoff.")
top=r['top']
paragraph(f"Fraud signals. Leading positive {r['linear_name']} terms included {', '.join(top['text'][:5])}. The largest positive structured coefficients included the San Mateo location, a California entry without a city and the design industry. Each association is conditional on the other inputs and their scaling. These signals do not prove fraud.")
e,f,g=r['error_analysis'][:3]
paragraph(f"False positives. A tax clerk ad (ID {e['id']}) had a logo and profile, but oil and energy and Houston increased its score relative to an average ad. A sales ad ({f['id']}) and a senior finance consultant role ({g['id']}) lacked both trust signals. Accounting also raised the latter score. These are legitimate ads where the model relied on patterns shared with scams.")
examples=r['error_analysis']
table('Table 6. Test errors. A score above the SVM cutoff flags fraud.',
      [['ID','Error','Margin','Logo','Profile','Words']]+
      [[z['id'],z['error'],fmt(z['score']),['No','Yes'][z['logo']],['Yes','No'][z['profile_missing']],z['words']] for z in examples[:3]+examples[6:8]],
      [42,35,46,38,47,42])
paragraph("FP denotes a false alert and FN a missed scam. The two missed scams also lacked profiles and logos. These omissions alone do not decide the prediction.")
heading('7. Conclusion')
paragraph("The SVM ranked fraud well, but optimizing the validation margin missed more scams on test than the default. Repeated employer templates may inflate a random split. An employer-disjoint evaluation would better test generalization.")
heading('8. AI Use Disclosure')
disclosure="OpenAI Codex (GPT-6) generated all notebook cells, report sections and supporting files, executed the local experiments and drafted the interpretation. Automated checks compared saved metrics with confusion counts and PDF tables. Student reproduction, independent analysis and acceptance of responsibility remain pending."
paragraph(disclosure)
heading('9. References')
paragraph("[1] S. Bansal. Real / Fake Job Posting Prediction. Employment Scam Aegean Dataset (EMSCAD), Kaggle, CC0. Dataset and download instructions in data/README.md.")
pdf.linkURL('https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction',(x,y,x+w,y+44))
paragraph("[2] F. Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830, 2011.")
finish(2)
pdf.save()
Path('report.tex').write_text('\n'.join(tex+[r'\end{document}']),encoding='utf8')
doc=PdfReader(file)
assert len(doc.pages)==2
assert url in [a.get_object()['/A']['/URI'] for a in doc.pages[0]['/Annots']]
