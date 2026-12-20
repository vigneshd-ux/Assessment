"""Object-oriented data, model, NLP and reporting pipelines for the assessment."""
from __future__ import annotations
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from datetime import datetime
import json, math, re, time
import numpy as np
import pandas as pd

ROOT=Path(__file__).parent; DATA=ROOT/'data'; OUTPUT=ROOT/'outputs'; OUTPUT.mkdir(exist_ok=True)

class DataIngestionPipeline:
    """Loads common file formats, normalizes, deduplicates, enriches and joins tables."""
    def load(self,path):
        p=Path(path); ext=p.suffix.lower()
        if ext=='.csv': return pd.read_csv(p)
        if ext in ('.xlsx','.xls'): return pd.read_excel(p)
        if ext=='.json':
            obj=json.loads(p.read_text(encoding='utf-8')); return pd.json_normalize(obj if isinstance(obj,list) else [obj])
        raise ValueError(f'Unsupported input format: {ext}')
    def clean(self,df):
        out=df.copy(); out.columns=[str(c).strip().lower().replace(' ','_') for c in out.columns]
        out=out.drop_duplicates()
        for c in out.select_dtypes(include='object'):
            out[c]=out[c].map(lambda v:v.strip() if isinstance(v,str) else v).replace({'':np.nan,'NA':np.nan,'N/A':np.nan,'null':np.nan})
            if re.search(r'(date|_at|_on)$',c): out[c]=pd.to_datetime(out[c],errors='coerce')
        for c in out.columns:
            if out[c].dtype=='object':
                numeric=pd.to_numeric(out[c],errors='coerce')
                if numeric.notna().mean()>.85: out[c]=numeric
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]): out[c]=out[c].fillna(out[c].median())
            else: out[c]=out[c].fillna('Unknown')
        return out
    def enrich(self,df,url,api_key='',timeout=5):
        if not url: return df.copy(),{'status':'skipped','reason':'ENRICHMENT_API_URL not configured'}
        req=Request(url,headers={'Authorization':f'Bearer {api_key}' if api_key else '', 'Accept':'application/json'})
        try:
            with urlopen(req,timeout=timeout) as r:
                if r.status<200 or r.status>=300: raise RuntimeError(f'Enrichment HTTP status {r.status}')
                payload=json.loads(r.read(500_000))
            extra=pd.json_normalize(payload if isinstance(payload,list) else [payload]); return df.merge(extra,how='left',on='customer_id'),{'status':'ok','records':len(extra)}
        except HTTPError as e: return df.copy(),{'status':'error','reason':f'HTTP {e.code}'}
        except (URLError,TimeoutError,ValueError,RuntimeError) as e: return df.copy(),{'status':'error','reason':str(e)}
    def join(self,left,right,key,how='inner'):
        if how not in ('inner','left','outer'): raise ValueError('Join must be inner, left, or outer.')
        return left.merge(right,on=key,how=how,suffixes=('_left','_right'))
    def aggregate(self,df,group,column): return df.groupby(group,dropna=False)[column].agg(['count','sum','mean','median']).reset_index()
    def ingest_folder(self,path):
        result={}
        for p in Path(path).glob('*'):
            if p.suffix.lower() in ('.csv','.xlsx','.xls','.json'):
                try: result[p.name]=self.clean(self.load(p))
                except Exception as e: result[p.name]={'error':str(e)}
        return result

class AnalyticsReporter:
    def __init__(self,out_dir=OUTPUT): self.out=Path(out_dir); self.out.mkdir(exist_ok=True,parents=True)
    def run(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        customers=pd.read_csv(DATA/'customers.csv'); sales=pd.read_csv(DATA/'sales.csv',parse_dates=['month']); tickets=pd.read_csv(DATA/'tickets.csv')
        figs=[]
        fig,ax=plt.subplots(figsize=(9,4)); ax.plot(sales.month,sales.revenue_inr,marker='o',color='#18764a'); ax.set(title='Monthly Revenue Trend',ylabel='Revenue (INR)',xlabel='Month'); ax.tick_params(axis='x',rotation=35); figs.append(('01_revenue_line.png',fig))
        fig,ax=plt.subplots(figsize=(8,4)); customers.groupby('area').spend_90d.sum().sort_values().plot.bar(ax=ax,color='#d29a2e'); ax.set(title='90-Day Sales by Area',ylabel='Sales (INR)',xlabel='Area'); figs.append(('02_area_sales_bar.png',fig))
        fig,ax=plt.subplots(figsize=(8,4)); ax.hist(customers.spend_90d,bins=14,color='#2f8e70',edgecolor='white'); ax.set(title='Customer 90-Day Spend Distribution',xlabel='Spend (INR)',ylabel='Customers'); figs.append(('03_spend_histogram.png',fig))
        fig,ax=plt.subplots(figsize=(8,4)); ax.scatter(customers.orders_90d,customers.spend_90d,c=customers.days_since_last_order,cmap='viridis',alpha=.8); ax.set(title='Order Frequency vs Spend',xlabel='Orders in 90 Days',ylabel='Spend (INR)'); figs.append(('04_orders_spend_scatter.png',fig))
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar(['Low','Medium','High'],[sum(x in t.lower() for t in tickets.message) for x in ['price','wrong','late']],color=['#d29a2e','#3b8270','#ba694d']); ax.set(title='Ticket Themes in Sample Queue',ylabel='Matching Tickets'); figs.append(('05_ticket_themes_bar.png',fig))
        for name,fig in figs: fig.tight_layout(); fig.savefig(self.out/name,dpi=150); plt.close(fig)
        summary={'customer_records':len(customers),'sales_months':len(sales),'ticket_records':len(tickets),'monthly_revenue_total_inr':round(float(sales.revenue_inr.sum()),2),'monthly_revenue_mean_inr':round(float(sales.revenue_inr.mean()),2),'missing_values_customers':int(customers.isna().sum().sum()),'duplicate_customer_rows':int(customers.duplicated().sum()),'visualizations':[n for n,_ in figs]}
        (self.out/'eda_summary.json').write_text(json.dumps(summary,indent=2)); (self.out/'eda_summary.md').write_text('# Exploratory Data Summary\n\n'+''.join(f'- **{k.replace("_"," ").title()}:** {v}\n' for k,v in summary.items()))
        return summary

def _preprocessor(frame, numeric, categorical=()):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    parts=[('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),list(numeric))]
    if categorical: parts.append(('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),list(categorical)))
    return ColumnTransformer(parts)

class CustomerModelSuite:
    def predict_customer(self,customer_id):
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        df=pd.read_csv(DATA/'customers.csv').sort_values('snapshot_date').reset_index(drop=True); df['spend_per_order']=df.spend_90d/df.orders_90d.clip(lower=1); df['log_spend']=np.log1p(df.spend_90d); df['support_recency_interaction']=df.support_tickets_90d*df.days_since_last_order
        row=df[df.customer_id==customer_id]
        if row.empty: return {'error':'Customer not found.'}
        features=['tenure_months','days_since_last_order','orders_90d','spend_90d','support_tickets_90d','spend_per_order','log_spend','support_recency_interaction']; cut=int(len(df)*.8); train=df.iloc[:cut]
        pipe=Pipeline([('prep',_preprocessor(df,features)),('model',LogisticRegression(max_iter=500,class_weight='balanced'))]); pipe.fit(train[features],train.churned_next_30d); risk=float(pipe.predict_proba(row[features])[0,1])
        return {'customer_id':customer_id,'churn_probability':round(risk,3),'risk_band':'High' if risk>=.65 else 'Monitor' if risk>=.35 else 'Low','model':'Logistic Regression; chronological training split; no post-snapshot features.'}
    def revenue(self):
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LinearRegression,Ridge,Lasso
        from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
        df=pd.read_csv(DATA/'sales.csv',parse_dates=['month']).sort_values('month').reset_index(drop=True); df['t']=np.arange(len(df)); df['month_num']=df.month.dt.month; df['quarter']=df.month.dt.quarter.astype(str); df['month_sin']=np.sin(2*np.pi*df.month_num/12); df['month_cos']=np.cos(2*np.pi*df.month_num/12); df['trend_season_interaction']=df.t*df.month_sin
        cols=['t','month_sin','month_cos','trend_season_interaction']; n=max(4,int(len(df)*.2)); train,test=df.iloc[:-n],df.iloc[-n:]; y=np.log1p(train.revenue_inr); yt=test.revenue_inr; results=[]
        for name,est in [('LinearRegression',LinearRegression()),('Ridge',Ridge(alpha=2.0)),('Lasso',Lasso(alpha=.002,max_iter=10000))]:
            pipe=Pipeline([('prep',_preprocessor(df,cols,['quarter'])),('model',est)]); pipe.fit(train[cols+['quarter']],y); pred=np.expm1(pipe.predict(test[cols+['quarter']])); results.append({'model':name,'mae_inr':round(float(mean_absolute_error(yt,pred)),2),'rmse_inr':round(float(np.sqrt(mean_squared_error(yt,pred))),2),'r2':round(float(r2_score(yt,pred)),3),'pipeline':'Imputer + scaler + one-hot quarter + engineered date/season interaction; fit on chronological training split only.'})
        return {'comparison':results,'best_by_rmse':min(results,key=lambda x:x['rmse_inr'])['model'],'next_month_estimate_inr':round(float(np.expm1(Pipeline([('prep',_preprocessor(df,cols,['quarter'])),('model',Ridge(alpha=2.0))]).fit(df[cols+['quarter']],np.log1p(df.revenue_inr)).predict(pd.DataFrame([{'t':len(df),'month_sin':0.5,'month_cos':0.866,'trend_season_interaction':len(df)*.5,'quarter':'1'}]))[0])),2)}
    def churn(self):
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import f1_score,roc_auc_score,confusion_matrix
        df=pd.read_csv(DATA/'customers.csv').sort_values('snapshot_date').reset_index(drop=True); df['spend_per_order']=df.spend_90d/df.orders_90d.clip(lower=1); df['log_spend']=np.log1p(df.spend_90d); df['support_recency_interaction']=df.support_tickets_90d*df.days_since_last_order
        features=['tenure_months','days_since_last_order','orders_90d','spend_90d','support_tickets_90d','spend_per_order','log_spend','support_recency_interaction']; split=int(len(df)*.8); train,test=df.iloc[:split],df.iloc[split:]; X,xt=train[features],test[features]; y,yt=train.churned_next_30d,test.churned_next_30d
        models=[('LogisticRegression',LogisticRegression(max_iter=500,class_weight='balanced')),('DecisionTree',DecisionTreeClassifier(max_depth=4,class_weight='balanced',random_state=41)),('RandomForest',RandomForestClassifier(n_estimators=160,max_depth=6,class_weight='balanced',random_state=41))]
        xgb_note='XGBoost unavailable; install compatible xgboost plus libomp.'
        try:
            from xgboost import XGBClassifier
            models.append(('XGBoost',XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,eval_metric='logloss',random_state=41,n_jobs=2,verbosity=0)))
            xgb_note='XGBoost included in comparison.'
        except Exception: pass
        res=[]
        for name,est in models:
            pipe=Pipeline([('prep',_preprocessor(df,features)),('model',est)]); pipe.fit(X,y); pred=pipe.predict(xt); proba=pipe.predict_proba(xt)[:,1]; res.append({'model':name,'f1':round(float(f1_score(yt,pred,zero_division=0)),3),'roc_auc':round(float(roc_auc_score(yt,proba)),3),'confusion_matrix':confusion_matrix(yt,pred).tolist(),'pipeline':'Median imputation and scaling fitted only on chronological training rows.'})
        return {'feature_columns':features,'split':'chronological 80/20; label is excluded from features','models':res,'xgboost_status':xgb_note,'best_by_f1':max(res,key=lambda x:x['f1'])['model']}
    def segment(self):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import silhouette_score
        df=pd.read_csv(DATA/'customers.csv'); cols=['spend_90d','orders_90d','days_since_last_order','support_tickets_90d']; X=StandardScaler().fit_transform(df[cols]); scores=[]
        for k in range(2,7):
            km=KMeans(n_clusters=k,n_init=10,random_state=41).fit(X); scores.append({'k':k,'inertia':round(float(km.inertia_),3),'silhouette':round(float(silhouette_score(X,km.labels_)),3)})
        best=max(scores,key=lambda x:x['silhouette']); labels=KMeans(n_clusters=best['k'],n_init=10,random_state=41).fit_predict(X)
        grouped=pd.DataFrame({'label':labels,'spend':df.spend_90d,'orders':df.orders_90d,'recency':df.days_since_last_order,'support':df.support_tickets_90d}).groupby('label').agg(customer_count=('label','size'),avg_90d_spend_inr=('spend','mean'),avg_orders_90d=('orders','mean'),avg_days_since_order=('recency','mean'),avg_support_requests=('support','mean')).round(1).reset_index()
        return {'features':cols,'k_scores':scores,'selected_k':best['k'],'segments':grouped.to_dict('records')}
    def run_all(self): return {'revenue':self.revenue(),'churn':self.churn(),'segmentation':self.segment()}

class TicketIntelligence:
    SEEDS=[('delivery late not arrived','Delivery','High','Negative','Complaint'),('wrong item delivered replace','Orders','Medium','Negative','Replacement'),('bulk wholesale price list','Wholesale','Low','Neutral','Price inquiry'),('refund damaged bag payment','Billing','High','Negative','Refund'),('upi payment failed deducted','Payments','High','Negative','Payment issue'),('store hours today open','General','Low','Neutral','Information'),('product quality fresh rice','Product','Medium','Neutral','Product question'),('discount offer monthly order','Sales','Low','Positive','Promotion'),('missing package order number','Delivery','High','Negative','Missing order'),('thanks quick delivery good service','General','Low','Positive','Praise')]
    def fit_baseline(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        texts=[]; labels=[]
        for text,cat,pri,sent,intent in self.SEEDS:
            for _ in range(7): texts.append(text); labels.append(cat)
        vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True); X=vec.fit_transform(texts); model=LogisticRegression(max_iter=500).fit(X,labels); self.vec,self.model=vec,model; return {'approach':'TF-IDF + Logistic Regression','training_examples':len(texts),'categories':sorted(set(labels)),'word2vec_glove_exploration':'Embedding comparison hook is documented; pretrained GloVe/Word2Vec vectors are not bundled.'}
    def classify(self,text):
        if not hasattr(self,'model'): self.fit_baseline()
        safe=re.sub(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b','[EMAIL]',text)
        p=self.model.predict_proba(self.vec.transform([safe]))[0]; category=self.model.classes_[int(np.argmax(p))]
        low=safe.lower(); priority='High' if any(x in low for x in ['late','not arrived','refund','damaged','deducted','failed','missing']) else 'Medium' if any(x in low for x in ['wrong','quality','replace']) else 'Low'
        sentiment='Negative' if any(x in low for x in ['late','wrong','damaged','failed','missing','not arrived']) else 'Positive' if any(x in low for x in ['thanks','good','great']) else 'Neutral'
        intent=next((i for x,i in [('refund','Refund'),('price','Price inquiry'),('replace','Replacement'),('deliver','Delivery request'),('upi','Payment issue')] if x in low),'General inquiry')
        ents={'names':re.findall(r'\b[A-Z][a-z]+\s+(?:Amma|Anna|Family|Stores|Mess)\b',text),'dates':re.findall(r'\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b',text),'monetary_amounts':re.findall(r'(?:₹|INR\s?)\s?[\d,]+(?:\.\d{1,2})?',text),'order_ids':re.findall(r'\bAK-(?:\d{4}|T-\d{3})\b',text)}
        return {'category':category,'category_confidence':round(float(max(p)),3),'priority':priority,'sentiment':sentiment,'intent':intent,'entities':ents,'pii_guard':'message text is not retained in the classifier'}

def run_research_artifacts():
    return {'eda':AnalyticsReporter().run(),'models':CustomerModelSuite().run_all(),'ticket_baseline':TicketIntelligence().fit_baseline()}

if __name__=='__main__': print(json.dumps(run_research_artifacts(),indent=2))
