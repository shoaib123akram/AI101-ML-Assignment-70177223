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
url='https://github.com/shoaib123akram/AI101-ML-Assignment-70177223/tree/main/B2_Wine_Review_Scores'
title='Task B2: Predicting Wine Critic Scores from Tasting Notes and Metadata'
file='../70177223_B2_Report.pdf'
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



def fmt(x): return f'{x:.6f}' if abs(x)<.00005 else f'{x:.4f}'
b=r['best']
s=r['scores']
m=s[b]
a=r['cleaning']
v={z['model']:z for z in r['trials'] if z['selected'] and z['features']=='combined'}
ridge,sgd,tree=[v[n]['params'] for n in ['Ridge','SGD','LightGBM']]
header('THE UNIVERSITY OF LAHORE  |  DEPARTMENT OF INTELLIGENT SYSTEMS  |  AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE',809,7.35,'Times-Bold')
header(title,787,14.5,'Times-Bold')
header('Shoaib Akram   |   Roll No. 70177223   |   Section C   |   Fall 2026   |   Instructor Dr. Muhammad Awais',770,10)
header(url,755,9,link=True)
column(0,742)
heading('1. Introduction')
paragraph(f"A critic describes a wine and assigns a score. How much of that score can we recover from the language after accounting for price and origin? Across three regressors, {b} led validation. Adding the note reduced its test mean absolute error by {r['relative']:.1f}%.")
heading('2. Problem Statement')
paragraph("Given one published tasting note and its metadata, estimate the critic's points. Mean absolute error (MAE) measures the average miss in points. Root mean squared error (RMSE) emphasizes large misses. R² measures the fraction of test score variance explained by predictions.")
heading('3. Dataset Used')
paragraph(f"Wine Reviews [1] contains reviews collected from Wine Enthusiast. We used winemag-data-130k-v2.csv under the Kaggle listing's CC BY-NC-SA 4.0 licence. Dropping the exported index left {r['shape'][1]-1} fields. We removed {a[1]['removed']:,} identical rows and {a[-1]['removed']} further repeated descriptions after normalizing Unicode, case, punctuation and whitespace. We kept the first occurrence. No notes or scores were missing.")
heading('4. Dataset Statistics')
table('Table 1. Review counts and cleaned score summary.',
      [['Measure','Value'],['Source rows',f"{r['shape'][0]:,}"],['Distinct notes',f"{r['clean']:,}"],
       ['Score range',f"{r['minimum']} to {r['maximum']}"],['Mean and standard deviation',f"{r['mean_points']:.2f} and {r['sd_points']:.2f}"],
       ['Missing prices',f"{r['missing_price']:,}"],['Words, mean / median',f"{r['mean_words']:.1f} / {r['median_words']:.0f}"],
       ['Train / validation / test',' / '.join(map(str,r['split']))]], [138,112])
figure('points_distribution','Figure 1. Most scores lie near the middle of the observed range.')
paragraph(f"Only {r['score_distribution'][-1]['count']:,} cleaned reviews scored 95 or above. On priced training wines, the Pearson correlation between points and log price was {r['corr']:.3f}. The most reviewed country was {r['top_countries'][0]['country']} and the leading variety was {r['top_varieties'][0]['variety']}.")
print(y)
column(1,742)
heading('5. Methodology')
sub('5.1 Learning Setting')
paragraph("Ridge shrinks coefficients, stochastic gradient descent (SGD) updates a linear model per example and LightGBM learns nonlinear interactions [2, 3]. All use training-mean centering.")
paragraph(f"Missing prices received the training median of USD {r['median_price']:.0f} and a separate flag. We standardized natural log price. Country, province, variety, winery and taster used one-hot indicators. Missing labels became Unknown. We grouped infrequent categories, requiring 40 observations and retaining up to 200 frequent levels per field plus Other.")
paragraph(f"Training notes supplied {r['vocabulary']:,} TF-IDF features alongside {r['structured']} metadata columns. Unigrams and bigrams required eight training reviews. Letter-only tokens exclude numeric scores. Log term frequency limits repetition and L2 normalization controls for note length.")
sub('5.2 Data Split Approach')
paragraph(f"After deduplication we split 80/10/10 with seed {r['seed']}. Only training rows fitted preprocessing. Validation MAE selected the model family and settings. We repeated its grid for each feature subset before evaluating the fixed models on the same test reviews.")
sub('5.3 Parameter Settings')
table('Table 2. Validation candidates and chosen settings.',
      [['Model','Candidates','Selected'],['Mean','Training mean',f"{r['center']:.2f}"],
       ['Ridge','Penalty 0.1, 1, 10',ridge['alpha']],
       ['SGD','Penalty 1e-5, 1e-4',sgd['alpha']],
       ['','Initial rate 0.01, 0.03',sgd['eta0']],
       ['LightGBM','Trees 90/160, rate 0.1/0.07',str(tree['n_estimators'])+'/'+str(tree['learning_rate'])],
       ['','Depth 6/8, leaves 31/47',str(tree['max_depth'])+'/'+str(tree['num_leaves'])],
       ['','L1 0.1/0.2, L2 1/2',str(tree['reg_alpha'])+'/'+str(tree['reg_lambda'])]], [52,135,63],8.8)
paragraph("SGD crossed both parameters. LightGBM paired the first values in each row and then the second values. Trees sampled 35% of columns.")
heading('6. Results and Analysis')
sub('6.1 Results')
def metrics(z):return [fmt(z[k]) for k in ['mae','rmse','r2']]
table('Table 3. Validation MAE and final test metrics.',
      [['Model','Val. MAE','MAE','RMSE','R²']]+[[n,fmt(z['mae'])]+metrics(s[n]) for n,z in v.items()],[55,51,44,44,56],8.6)
finish(1)
column(0,806)
table('Table 4. Test ablation with independent validation tuning.',
      [['Inputs','MAE','RMSE','R²']]+[[z['model'].title()]+metrics(z) for z in r['ablation_results']],[78,58,58,56])
sub('6.2 Analysis')
paragraph(f"How much does the note add? Metadata alone gave {fmt(s['metadata']['mae'])} MAE. Adding text reduced this by {r['gain']:.4f} points ({r['relative']:.2f}%). The comparison holds origin, price, producer, grape and reviewer inputs fixed. Text alone had MAE {fmt(s['text']['mae'])}.")
figure('residual_plot','Figure 2. Residuals are observed minus predicted scores. Points above zero indicate underprediction.')
bands=r['score_band_errors']
table('Table 5. Error by observed score with mean predictions.',
      [['Band','Count','Actual','Predicted','MAE']]+[[z['band'],z['count'],f"{z['actual']:.2f}",f"{z['predicted']:.2f}",fmt(z['mae'])] for z in bands],[51,42,50,56,51])
lo=r['lowest']
hi=bands[-1]
paragraph(f"Why do extremes suffer? Mean residual was {r['residual_mean']:.3f} points overall, masking opposite biases. For {lo['count']} reviews scoring 80-82, predictions averaged {lo['predicted']:.2f} against {lo['actual']:.2f}. For 95 and above they averaged {hi['predicted']:.2f} against {hi['actual']:.2f}.")
paragraph("The middle of the scale supplies many more examples. When similar descriptions receive different scores, squared loss rewards predictions near their conditional mean. Regularization also shrinks unusual estimates. Together these effects pull predictions inward.")
e=r['error_analysis'][0]
f=next(z for z in r['error_analysis'] if z['band']!=e['band'])
paragraph(f"Large misses. Source row {e['row']} ({e['variety']}) scored {e['points']} but the model predicted {e['prediction']:.2f}. Row {f['row']} ({f['variety']}) scored {f['points']} versus {f['prediction']:.2f} predicted. Both illustrate the limits of a single point estimate.")
paragraph(f"The overall MAE weights each review equally. The {bands[1]['count']:,} reviews scoring 85-89 have far more influence on this average than the {hi['count']} in the highest band. For a shortlist of exceptional wines, the high-band error is more informative than the global score.")
print(y)
column(1,806)
words=r['word_coefficients']
table('Table 6. Combined Ridge coefficients on TF-IDF features.',
      [['Higher','Weight','Lower','Weight']]+[[words[-i-1]['term'],fmt(words[-i-1]['coefficient']),words[i]['term'],fmt(words[i]['coefficient'])] for i in range(5)],[78,47,78,47],8.9)
paragraph("Which words matter? Positive coefficients raise the fitted score when other features are fixed. Negative terms lower it. These weights apply to normalized TF-IDF values, so seeing a word once does not change the score by its full coefficient.")
c=r['structured_coefficients']
def offsets(prefix):
    group=[z for z in c if z['feature'].startswith(prefix+'_') and 'infrequent' not in z['feature'] and 'Unknown' not in z['feature']]
    return max(group,key=lambda z:z['coefficient']),min(group,key=lambda z:z['coefficient'])
high,low=offsets('country')
paragraph(f"Price and origin. A one-standard-deviation rise in log price corresponded to {c[0]['coefficient']:+.3f} points in Ridge. Country indicators ranged from {low['coefficient']:+.3f} for {low['feature'][8:]} to {high['coefficient']:+.3f} for {high['feature'][8:]}. These offsets capture associations with the wines reviewed and may reflect correlated regional and producer effects.")
table('Table 7. Selected Ridge offsets for known metadata values.',
      [['Field','Level','Coefficient']]+[[field.title(),z['feature'][len(field)+1:][:23],fmt(z['coefficient'])] for field in ['province','variety'] for z in offsets(field)],[55,128,67],8.8)
paragraph(f"Without deduplication, copies could fall on opposite sides of a random split. A model could then recognize the same tasting phrases and metadata, making error look artificially small. The {r['shape'][0]-r['clean']:,} removed rows show the scope for overlap. We did not run a contaminated split, so the size of any bias is unknown.")
heading('7. Conclusion')
paragraph(f"{b} achieved {fmt(m['mae'])} test MAE. Tasting notes added information beyond metadata, but extreme scores remained difficult. A future split by winery or vintage would test transfer to unfamiliar producers or harvests.")
heading('8. AI Use Disclosure')
disclosure="OpenAI Codex (GPT-6) generated every notebook cell and report section, ran the local experiments and drafted the interpretation. Automated checks compared notebook tables, saved metrics and the PDF. Student reproduction, independent analysis and acceptance of responsibility remain pending."
paragraph(disclosure)
heading('9. References')
paragraph("[1] Wine Enthusiast. Wine Reviews, distributed by zynicide on Kaggle. CC BY-NC-SA 4.0. kaggle.com/datasets/zynicide/wine-reviews")
pdf.linkURL('https://www.kaggle.com/datasets/zynicide/wine-reviews',(x,y,x+w,y+44))
paragraph("[2] F. Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830, 2011.")
paragraph("[3] G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.")
finish(2)
pdf.save()
Path('report.tex').write_text('\n'.join(tex+[r'\end{document}']),encoding='utf8')
doc=PdfReader(file)
assert len(doc.pages)==2
assert url in [a.get_object()['/A']['/URI'] for a in doc.pages[0]['/Annots']]
