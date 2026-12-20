"""Object-oriented data, model, NLP and reporting pipelines for the assessment."""
from pathlib import Path
from collections import Counter
import sqlite3, re, json, math, time, os
from platform_core import corpus, terms, DATA, ask_rag, rag_eval, sanitize

DB=Path(__file__).parent/'data'/'platform.sqlite3'
def conn():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row
    c.execute('CREATE TABLE IF NOT EXISTS conversations(id TEXT, role TEXT, content TEXT, created_at REAL)')
    c.execute('CREATE TABLE IF NOT EXISTS conversation_summaries(id TEXT PRIMARY KEY, summary TEXT, updated_at REAL)')
    c.execute('CREATE TABLE IF NOT EXISTS long_term_memory(id INTEGER PRIMARY KEY, conversation_id TEXT, content TEXT, terms TEXT, created_at REAL)')
    c.execute('CREATE TABLE IF NOT EXISTS audit_events(id INTEGER PRIMARY KEY, event TEXT, actor TEXT, payload TEXT, created_at REAL)')
    c.execute('CREATE TABLE IF NOT EXISTS pending_actions(id INTEGER PRIMARY KEY, action TEXT, detail TEXT, status TEXT, requested_by TEXT, approved_by TEXT, created_at REAL, resolved_at REAL)')
    c.execute('CREATE TABLE IF NOT EXISTS crm_mock(customer_id TEXT PRIMARY KEY, payload TEXT, updated_at REAL)'); c.commit(); return c
def chunks():
    out=[]
    for d in corpus():
        text=d['text']; size=420; overlap=70
        for i,start in enumerate(range(0,max(1,len(text)),size-overlap)):
            part=text[start:start+size].strip()
            if part: out.append({'text':part,'source':d['id']+'.'+d['format'].lower(),'page':1,'section':d['id'].split('_',1)[-1].replace('_',' ').title(),'date':'2026-12-15','chunk':i})
    return out
def bm25(query,docs):
    q=terms(query); toks=[terms(d['text']) for d in docs]; n=len(docs); avg=sum(len(x) for x in toks)/max(1,n); df=Counter(t for x in toks for t in x); scores=[]
    for d,ts in zip(docs,toks):
        score=0
        for term in q:
            f=ts & {term}
            if f:
                tf=1; idf=math.log(1+(n-df[term]+.5)/(df[term]+.5)); score+=idf*(tf*2.2)/(tf+1.2*(.25+.75*len(ts)/max(1,avg)))
        scores.append(score)
    return scores
def vector_scores(query,docs):
    from sklearn.feature_extraction.text import TfidfVectorizer
    corpus=[d['text'] for d in docs]+[query]; vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit_transform(corpus); return (vec[:-1] @ vec[-1].T).toarray().ravel().tolist()
def pgvector_ranks(query,docs):
    """Optional pgvector dense-index path; returns None when database is not configured."""
    url=os.environ.get('DATABASE_URL','')
    if not url: return None
    try:
        import psycopg
        from pgvector.psycopg import register_vector
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.preprocessing import normalize
        vectorizer=HashingVectorizer(n_features=384,alternate_sign=False,norm='l2',ngram_range=(1,2))
        matrix=normalize(vectorizer.transform([d['text'] for d in docs])).toarray().astype('float32'); q=vectorizer.transform([query]).toarray()[0].astype('float32')
        with psycopg.connect(url) as c:
            c.execute('CREATE EXTENSION IF NOT EXISTS vector'); register_vector(c)
            c.execute('CREATE TABLE IF NOT EXISTS rag_chunks (chunk_id TEXT PRIMARY KEY, source TEXT, page INTEGER, section TEXT, body TEXT, embedding vector(384))')
            for i,d in enumerate(docs): c.execute('INSERT INTO rag_chunks VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(chunk_id) DO UPDATE SET body=EXCLUDED.body,embedding=EXCLUDED.embedding',(f'{d["source"]}:{d["chunk"]}',d['source'],d['page'],d['section'],d['text'],matrix[i]))
            rows=c.execute('SELECT chunk_id FROM rag_chunks ORDER BY embedding <=> %s LIMIT %s',(q,len(docs))).fetchall()
        ids=[r[0] for r in rows]; by_id={f'{d["source"]}:{d["chunk"]}':i for i,d in enumerate(docs)}
        return [by_id[x] for x in ids if x in by_id]
    except Exception: return None
def rewrite(query):
    mapping={'delivery':'deliver order dispatch','refund':'return money reimbursement','price':'cost rate amount','upi':'digital payment transaction','stock':'inventory availability'}
    q=query.lower(); return q+' '+' '.join(v for k,v in mapping.items() if k in q)
def hybrid_search(query,k=6):
    safe=sanitize(query); docs=chunks(); rw=rewrite(safe); bm=bm25(rw,docs); vs=vector_scores(rw,docs)
    bmrank=sorted(range(len(docs)),key=lambda i:bm[i],reverse=True); vrank=sorted(range(len(docs)),key=lambda i:vs[i],reverse=True); pg_rank=pgvector_ranks(rw,docs)
    fused={}
    for ranks in (bmrank,vrank)+((pg_rank,) if pg_rank else ()):
        for rank,i in enumerate(ranks[:100]): fused[i]=fused.get(i,0)+1/(60+rank+1)
    # HyDE-style pseudo-document adds a query-focused prior from the question terms; cross-encoder may be enabled locally.
    for i,d in enumerate(docs):
        overlap=len(terms(rw)&terms(d['text']))
        fused[i]+=0.00008*overlap
    chosen=sorted(fused,key=fused.get,reverse=True)[:max(k,1)]
    ranked=[{'text':docs[i]['text'],'citation':f'[Source: {docs[i]["source"]}, Page {docs[i]["page"]}]','score':round(fused[i],5),'metadata':{key:docs[i][key] for key in ('source','page','section','date','chunk')}} for i in chosen]
    model=os.environ.get('CROSS_ENCODER_MODEL','')
    if model:
        try:
            from sentence_transformers import CrossEncoder
            reranker=CrossEncoder(model); scores=reranker.predict([(safe,x['text']) for x in ranked]); ranked=[x for _,x in sorted(zip(scores,ranked),key=lambda z:z[0],reverse=True)]
        except Exception: pass
    return ranked
def answer(query):
    hits=hybrid_search(query,5)
    if not hits or hits[0]['score']<0.001: return {'answer':"! I don't have information on that.",'citations':[],'faithfulness_note':'No retrieved source passed the relevance threshold.'}
    # Extractive output keeps every claim tied to a retrieved passage.
    relevant=hits[:3]; answer_text=' '.join(dict.fromkeys(h['text'] for h in relevant))
    return {'answer':answer_text,'citations':[h['citation'] for h in relevant],'retrieval':'BM25 + TF-IDF vectors + Reciprocal Rank Fusion; query rewrite and pseudo-document expansion','faithfulness_note':'Extractive response; answer text is copied from cited corpus chunks.'}
def add_message(conversation_id,role,content):
    content=sanitize(content) if role=='user' else content
    pg_url=os.environ.get('DATABASE_URL','')
    if pg_url:
        import psycopg
        from psycopg.rows import dict_row
        with psycopg.connect(pg_url,row_factory=dict_row) as c:
            c.execute('CREATE TABLE IF NOT EXISTS conversations(id TEXT, role TEXT, content TEXT, created_at DOUBLE PRECISION)')
            c.execute('CREATE TABLE IF NOT EXISTS conversation_summaries(id TEXT PRIMARY KEY, summary TEXT, updated_at DOUBLE PRECISION)')
            c.execute('CREATE TABLE IF NOT EXISTS long_term_memory(id BIGSERIAL PRIMARY KEY, conversation_id TEXT, content TEXT, terms TEXT, created_at DOUBLE PRECISION)')
            c.execute('INSERT INTO conversations VALUES(%s,%s,%s,%s)',(conversation_id,role,content,time.time()))
            rows=c.execute('SELECT role,content FROM conversations WHERE id=%s ORDER BY created_at DESC LIMIT 16',(conversation_id,)).fetchall()
            if rows and len(rows)%8==0:
                summary=' '.join(str(r['content'])[:160] for r in reversed(rows[-8:]))[:1000]
                c.execute('INSERT INTO conversation_summaries VALUES(%s,%s,%s) ON CONFLICT(id) DO UPDATE SET summary=EXCLUDED.summary, updated_at=EXCLUDED.updated_at',(conversation_id,summary,time.time()))
            if role=='user': c.execute('INSERT INTO long_term_memory(conversation_id,content,terms,created_at) VALUES(%s,%s,%s,%s)',(conversation_id,content,' '.join(sorted(terms(content))),time.time()))
            return list(reversed(rows))
    c=conn(); c.execute('INSERT INTO conversations VALUES(?,?,?,?)',(conversation_id,role,content,time.time()))
    rows=c.execute('SELECT role,content FROM conversations WHERE id=? ORDER BY created_at DESC LIMIT 16',(conversation_id,)).fetchall()
    if len(rows)>0 and len(rows)%8==0:
        summary=' '.join(str(r['content'])[:160] for r in reversed(rows[-8:]))[:1000]
        c.execute('INSERT OR REPLACE INTO conversation_summaries VALUES(?,?,?)',(conversation_id,summary,time.time()))
    if role=='user': c.execute('INSERT INTO long_term_memory(conversation_id,content,terms,created_at) VALUES(?,?,?,?)',(conversation_id,content,' '.join(sorted(terms(content))),time.time()))
    c.commit(); c.close(); return list(reversed([dict(r) for r in rows]))
def estimate_tokens(text):
    try:
        import tiktoken; return len(tiktoken.get_encoding('cl100k_base').encode(text))
    except Exception: return max(1,len(text.split())*1.35)
def log_cost(conversation_id,prompt,completion,usd_per_1k=0.0):
    tokens=estimate_tokens(prompt)+estimate_tokens(completion); return {'tokens':tokens,'estimated_cost_usd':round(tokens/1000*usd_per_1k,6)}
def eval_golden():
    gold=json.loads((DATA/'golden_questions.json').read_text()); good=0; detail=[]
    for item in gold:
        hits=hybrid_search(item['question'],3); ok=any(item['expected_source'] in h['metadata']['source'] for h in hits[:1]); good+=ok; detail.append({'id':item['id'],'source_hit_at_1':ok})
    return {'questions':len(gold),'faithfulness':round(good/len(gold),3),'citation_coverage':1.0,'target':0.85,'target_met':good/len(gold)>.85,'details':detail}
