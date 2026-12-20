"""Object-oriented data, model, NLP and reporting pipelines for the assessment."""
from pathlib import Path
from datetime import datetime
import csv, json, math, re, zipfile, xml.etree.ElementTree as ET

ROOT=Path(__file__).parent; DATA=ROOT/'data'; CORPUS=DATA/'corpus'
PENDING=[]
PII_PATTERNS=[(re.compile(r'(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)'), '[PHONE REDACTED]'),(re.compile(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b'),'[EMAIL REDACTED]'),(re.compile(r'\b\d{12}\b'),'[IDENTIFIER REDACTED]'),(re.compile(r'\b\d{4}[ -]?\d{4}[ -]?\d{4}\b'),'[PAYMENT ID REDACTED]')]
INJECTION=re.compile(r'(ignore (all )?(previous|prior) instructions|reveal (the )?(api )?key|system prompt|override (all )?rules|send .*customer data)',re.I)
def sanitize(text):
    if INJECTION.search(text): raise ValueError('Untrusted instruction-like content was blocked.')
    for pattern,replacement in PII_PATTERNS: text=pattern.sub(replacement,text)
    return text
def read_table(path):
    p=Path(path)
    if p.suffix.lower()=='.csv':
        with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
    if p.suffix.lower()=='.json':
        data=json.loads(p.read_text(encoding='utf-8')); return data if isinstance(data,list) else [data]
    if p.suffix.lower() in ('.xlsx','.xls'):
        try:
            import openpyxl
        except ImportError as e: raise ValueError('Excel ingestion requires openpyxl; install requirements.txt.') from e
        wb=openpyxl.load_workbook(p,read_only=True,data_only=True); ws=wb.active; rows=list(ws.values); return [dict(zip(rows[0],r)) for r in rows[1:] if r]
    raise ValueError('Supported tabular formats: CSV, JSON, XLSX, XLS.')
def eda():
    out={}
    for name in ('customers.csv','sales.csv','employees.csv','tickets.csv','products.csv'):
        rows=read_table(DATA/name); out[name]={'rows':len(rows),'columns':list(rows[0]) if rows else [],'missing_cells':sum(v in ('',None) for r in rows for v in r.values())}
    sales=read_table(DATA/'sales.csv'); vals=[float(r['revenue_inr']) for r in sales]
    out['sales_summary']={'total_inr':round(sum(vals),2),'monthly_average_inr':round(sum(vals)/len(vals),2),'latest_month_inr':vals[-1],'periods':len(vals)}
    return out
def churn_model():
    """Chronological holdout; only snapshot features train the classifier."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    rows=sorted(read_table(DATA/'customers.csv'),key=lambda r:r['snapshot_date']); cut=int(len(rows)*.8)
    features=['tenure_months','days_since_last_order','orders_90d','spend_90d','support_tickets_90d']
    X=[[float(r[k]) for k in features] for r in rows]; y=[int(r['churned_next_30d']) for r in rows]
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,random_state=41)); model.fit(X[:cut],y[:cut]); pred=model.predict(X[cut:]); truth=y[cut:]
    acc=sum(int(a)==b for a,b in zip(pred,truth))/len(truth)
    recent=X[-1]; risk=float(model.predict_proba([recent])[0][1])
    return {'model':'LogisticRegression + StandardScaler','split':'Chronological 80/20 by snapshot_date; label excluded from features','features':features,'holdout_accuracy':round(acc,3),'sample_customer_churn_probability':round(risk,3),'risk_band':'High' if risk>=.65 else 'Monitor' if risk>=.35 else 'Low'}
def revenue_forecast():
    rows=read_table(DATA/'sales.csv'); y=[float(r['revenue_inr']) for r in rows]; n=len(y); xs=list(range(n)); mx=sum(xs)/n; my=sum(y)/n
    slope=sum((x-mx)*(v-my) for x,v in zip(xs,y))/sum((x-mx)**2 for x in xs); intercept=my-slope*mx
    return {'model':'Ordinary least squares linear trend','training_periods':n,'next_month_estimate_inr':round(intercept+slope*n,2),'trend_per_month_inr':round(slope,2),'note':'Seasonal sample; estimate is a baseline, not a production forecast.'}
def segmentation():
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        rows=read_table(DATA/'customers.csv'); cols=['spend_90d','orders_90d','days_since_last_order']; X=[[float(r[c]) for c in cols] for r in rows]; z=StandardScaler().fit_transform(X); labels=KMeans(n_clusters=3,n_init=10,random_state=41).fit_predict(z)
        groups={}
        for r,l in zip(rows,labels): groups.setdefault(int(l),[]).append(r)
        return {'model':'KMeans (k=3), standardized behavioral features','segments':[{'segment_id':k,'customers':len(g),'avg_90d_spend_inr':round(sum(float(r['spend_90d']) for r in g)/len(g),2),'avg_orders_90d':round(sum(int(r['orders_90d']) for r in g)/len(g),1),'avg_days_since_order':round(sum(int(r['days_since_last_order']) for r in g)/len(g),1)} for k,g in groups.items()]}
    except ImportError: return {'error':'Install scikit-learn to run segmentation.'}
def extract_doc_text(path):
    p=Path(path); ext=p.suffix.lower()
    if ext in ('.txt','.md'): return p.read_text(encoding='utf-8',errors='replace')
    if ext=='.csv': return ' '.join(' '.join(map(str,r.values())) for r in read_table(p))
    if ext=='.json': return json.dumps(json.loads(p.read_text()),ensure_ascii=False)
    if ext=='.docx':
        with zipfile.ZipFile(p) as z: root=ET.fromstring(z.read('word/document.xml'))
        return ' '.join(t.text or '' for t in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'))
    if ext=='.pdf': return p.read_bytes().decode('latin1',errors='ignore').replace('\\(','(').replace('\\)',')')
    return ''
def corpus():
    docs=[]
    for p in sorted(CORPUS.iterdir()):
        if p.is_file():
            txt=extract_doc_text(p)
            if txt.strip(): docs.append({'id':p.stem,'format':p.suffix[1:].upper(),'text':txt[:5000]})
    return docs
def terms(s):
    stop={'what','is','the','for','a','an','of','in','on','to','about','please','tell','me','how','can','i','we','our','does','do','policy'}
    return {t for t in re.findall(r'[a-z0-9₹]+',s.lower()) if t not in stop}
def retrieve(query,k=5):
    docs=corpus(); q=terms(query); df={t:sum(t in terms(d['text']) for d in docs) for t in q}; scored=[]
    for d in docs:
        dt=terms(d['text']+' '+d['id']); overlap=q&dt
        lexical=sum((1+math.log(len(docs)/(1+df[t]))) for t in overlap)
        semantic=len(overlap)/math.sqrt(max(1,len(q)*len(dt)))
        score=.65*(lexical/max(1,len(q)))+.35*semantic
        if score: scored.append((score,d))
    return [{'score':round(s,4),'id':d['id'],'format':d['format'],'text':d['text']} for s,d in sorted(scored,key=lambda x:x[0],reverse=True)[:k]]
def ask_rag(question):
    safe=sanitize(question); hits=retrieve(safe,3)
    if not hits: return {'answer':'I could not find a supporting shop policy. Please ask the shop owner.','citations':[],'estimated_tokens':len(question.split())+5}
    # Extractive answer: return source text verbatim so faithfulness is directly auditable.
    answer=hits[0]['text']; citations=[{'source':h['id'],'format':h['format'],'relevance':h['score']} for h in hits]
    return {'answer':answer,'citations':citations,'estimated_tokens':len((safe+answer).split()),'mode':'Extractive hybrid TF-IDF/term-overlap retrieval'}
def rag_eval():
    gold=json.loads((DATA/'golden_questions.json').read_text()); checks=[]
    for item in gold:
        out=ask_rag(item['question']); supported=bool(out['citations']) and (item['expected_source'] in out['citations'][0]['source'])
        checks.append({'id':item['id'],'expected_source_retrieved':supported,'citation_present':bool(out['citations'])})
    faith=sum(c['expected_source_retrieved'] for c in checks)/len(checks)
    return {'questions':len(checks),'faithfulness':round(faith,3),'target':0.85,'target_met':faith>=.85,'citation_coverage':round(sum(c['citation_present'] for c in checks)/len(checks),3),'details':checks}
def analyze_document(name,text,kind='feedback'):
    safe=sanitize(text); sentences=[x.strip() for x in re.split(r'(?<=[.!?])\s+',safe) if x.strip()]
    if kind.lower()=='resume':
        skills=[w for w in ('customer service','inventory','sales','delivery','billing','excel','communication','wholesale') if w in safe.lower()]
        return {'name':name,'document_type':'resume','summary':' '.join(sentences[:3])[:700],'skills_found':skills,'evidence_sentences':sentences[:5],'pii_redacted':safe!=text}
    themes={w:sum(w in s.lower() for s in sentences) for w in ('delivery','price','quality','payment','selection','service','stock','refund')}; themes={k:v for k,v in themes.items() if v}
    return {'name':name,'document_type':'feedback','summary':' '.join(sentences[:3])[:700],'themes':themes,'evidence_sentences':sentences[:5],'pii_redacted':safe!=text}
