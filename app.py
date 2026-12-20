#!/usr/bin/env python3
"""Object-oriented data, model, NLP and reporting pipelines for the assessment."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse
import json, html, os, time, csv, io, threading, urllib.request, errno
from platform_core import eda, churn_model, revenue_forecast, segmentation, analyze_document, ask_rag, rag_eval, read_table, DATA, PENDING as CORE_PENDING

def load_env_file():
    env_path=__import__('pathlib').Path(__file__).parent/'.env'
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if '=' in line and not line.lstrip().startswith('#'):
                k,v=line.split('=',1); os.environ.setdefault(k.strip(),v.strip().strip('"\''))
load_env_file()
API_KEY=os.environ.get('API_KEY','')
RATE_LIMIT=int(os.environ.get('RATE_LIMIT_PER_MINUTE','60'))
MAX_TOKENS=int(os.environ.get('MAX_TOKENS_PER_RUN','2500'))
MAX_COST=float(os.environ.get('MAX_COST_USD_PER_RUN','0.05'))
REQUESTS={}; REQUEST_LOCK=threading.Lock()

CUSTOMERS = [
    {"id":"AK-1001","name":"Meenakshi Amma","segment":"Regular customer","region":"Madurai","arr":18400,"health":42,"tickets":3,"last_contact":"2026-12-08"},
    {"id":"AK-1002","name":"Kumar Stores","segment":"Wholesale customer","region":"Madurai","arr":42600,"health":81,"tickets":0,"last_contact":"2026-12-14"},
    {"id":"AK-1003","name":"Lakshmi Akka","segment":"Regular customer","region":"Thiruparankundram","arr":12600,"health":58,"tickets":2,"last_contact":"2026-12-10"},
    {"id":"AK-1004","name":"Selvam Anna","segment":"Regular customer","region":"Madurai","arr":8900,"health":91,"tickets":0,"last_contact":"2026-12-15"},
    {"id":"AK-1005","name":"Rani Mess","segment":"Wholesale customer","region":"Madurai","arr":58200,"health":35,"tickets":4,"last_contact":"2026-12-05"},
    {"id":"AK-1006","name":"Muthu Family","segment":"Regular customer","region":"Avaniyapuram","arr":15300,"health":68,"tickets":1,"last_contact":"2026-12-12"},
]
TICKETS = [
    {"id":"AK-2041","customer":"Meenakshi Amma","subject":"Pongal rice order has not arrived","text":"The raw rice order I placed yesterday has not arrived this morning. Can you deliver it by noon?","priority":"High","team":"Delivery","sentiment":"Urgent","sla":"Reply within 1 hour"},
    {"id":"AK-2042","customer":"Kumar Stores","subject":"Please send the wholesale price list","text":"Please send wholesale prices for sugar, cooking oil, and lentils.","priority":"Low","team":"Wholesale","sentiment":"Neutral","sla":"By this evening"},
    {"id":"AK-2043","customer":"Lakshmi Akka","subject":"The wrong item was delivered","text":"I received sunflower oil instead of sesame oil. Can you replace it?","priority":"Medium","team":"Orders","sentiment":"Concerned","sla":"Within 4 hours"},
]
DOCS = [
    {"name":"Customer feedback","type":"Feedback","summary":"Customers asked for grocery delivery, more rice varieties, monthly shopping lists, and UPI payments.","score":"4 recurring requests","evidence":"Home delivery, rice varieties, monthly lists, UPI"},
    {"name":"Pongal festival sales notes","type":"Shop notes","summary":"Demand for raw rice, jaggery, ghee, cashews, cardamom, and sugar cane rises during Pongal week. Check stock in advance.","score":"Seasonal demand trend","evidence":"Higher demand for staples during Pongal week"},
]
POLICIES = [
    {"title":"Order and delivery policy","text":"Local orders placed before 11 a.m. should be delivered the same day when possible. If an item is out of stock, confirm with the customer before sending a substitute."},
    {"title":"Customer privacy policy","text":"Use customer phone numbers and addresses only to fulfill orders. Do not send promotional messages without the customer’s consent."},
    {"title":"Discount and refund policy","text":"Special discounts or refunds above ₹500 require owner approval. Verify the receipt details and confirm with the customer."},
]
PENDING = []

def money(x): return "₹" + format(x, ",")
def pct(x): return f"{x}%"
def page():
    churn = sorted(CUSTOMERS, key=lambda c:c["health"])
    risk = sum(c["arr"] for c in CUSTOMERS if c["health"] < 60)
    arr = sum(c["arr"] for c in CUSTOMERS)
    cards = [("Monthly sales",money(arr),"6 customer accounts"),("Sales needing attention",money(risk),"Customer visits have declined"),("Follow up",str(sum(c["health"]<60 for c in CUSTOMERS)),"Suggested friendly check-in"),("Open requests",str(len(TICKETS)),"Delivery · Pricing · Orders")]
    card_html="".join(f'<article class="metric"><span>{a}</span><strong>{b}</strong><small>{c}</small></article>' for a,b,c in cards)
    rows="".join(f'<tr><td><b>{c["name"]}</b><small>{c["id"]} · {c["segment"]}</small></td><td>{c["region"]}</td><td>{money(c["arr"])}</td><td><span class="pill {"bad" if c["health"]<50 else "warn" if c["health"]<70 else "good"}">{c["health"]}</span></td><td>{pct(max(8,min(82,round((100-c["health"])*.85))))}</td><td>{c["tickets"]}</td><td>{c["last_contact"]}</td></tr>' for c in churn)
    ticket_html="".join(f'<div class="ticket"><div class="ticket-top"><b>{t["subject"]}</b><span class="pill {"bad" if t["priority"] in ["Critical","High"] else "good"}">{t["priority"]}</span></div><small>{t["id"]} · {t["customer"]} · {t["team"]} · SLA {t["sla"]}</small><p>{t["text"]}</p><small>Sentiment: {t["sentiment"]}</small></div>' for t in TICKETS)
    doc_html="".join(f'<div class="doc"><span class="tag">{d["type"]}</span><b>{d["name"]}</b><p>{d["summary"]}</p><small><b>{d["score"]}</b> · Evidence: {d["evidence"]}</small></div>' for d in DOCS)
    policy_html="".join(f'<div class="policy"><b>{p["title"]}</b><p>{p["text"]}</p></div>' for p in POLICIES)
    pending_html="".join(f'<div class="ticket"><b>{html.escape(x["action"])}</b><p>{html.escape(x["detail"])}</p><span class="pill warn">Awaiting human approval</span><form method="post" action="/approve"><input type="hidden" name="id" value="{i}"><button>Approve action</button></form></div>' for i,x in enumerate(PENDING)) or '<p class="muted">No actions waiting for approval.</p>'
    return f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Anachi Kadai · Shop dashboard</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#fbf8f0;color:#27352d;font:14px system-ui,"Segoe UI",sans-serif}}aside{{position:fixed;inset:0 auto 0 0;width:220px;background:#174b37;color:#e1eadf;padding:27px 18px}}.brand{{font-size:17px;font-weight:700;color:white;margin:0 0 38px}}.brand i{{background:#d99a28;border-radius:8px;padding:7px;margin-right:8px;color:#173d2d;font-style:normal}}nav a{{display:block;color:#c1d4c6;text-decoration:none;padding:12px;border-radius:8px;margin:3px 0}}nav a:first-child{{background:#286348;color:white}}.workspace{{position:absolute;bottom:22px;color:#c1d4c6;font-size:12px}}main{{margin-left:220px;padding:30px 38px;max-width:1500px}}header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:26px}}h1{{font-size:25px;margin:0}}h2{{font-size:17px;margin:0 0 18px}}.muted,small{{color:#778176}}.user{{background:white;padding:9px 13px;border:1px solid #e8e4d8;border-radius:24px}}.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin-bottom:22px}}.metric,.panel{{background:white;border:1px solid #ece7db;border-radius:12px;padding:19px;box-shadow:0 2px 5px #16243a08}}.metric span,.metric small{{display:block;color:#778176}}.metric strong{{display:block;font-size:25px;margin:13px 0 4px;color:#174b37}}.layout{{display:grid;grid-template-columns:1.45fr 1fr;gap:17px;margin-bottom:17px}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap}}th{{font-size:11px;color:#778176;text-transform:uppercase;letter-spacing:.06em}}th,td{{padding:12px 9px;border-bottom:1px solid #f0ede5}}td small{{display:block;margin-top:4px}}.pill,.tag{{border-radius:20px;padding:5px 9px;font-size:11px;font-weight:650}}.bad{{background:#fff0ed;color:#c14332}}.warn{{background:#fff4d6;color:#946300}}.good{{background:#e9f5e9;color:#16754a}}.ticket,.doc,.policy{{padding:14px 0;border-bottom:1px solid #f0ede5}}.ticket:last-child,.doc:last-child,.policy:last-child{{border-bottom:0}}.ticket-top{{display:flex;justify-content:space-between;gap:10px}}p{{color:#586579;line-height:1.55;margin:9px 0}}.tag{{background:#fff4d6;color:#80570b;margin-right:8px}}form{{display:inline-block;margin:10px 0 0 10px}}button{{border:0;background:#b87719;color:white;padding:9px 13px;border-radius:7px;font-weight:600;cursor:pointer}}input,textarea,select{{font:inherit;border:1px solid #e2ddcf;padding:10px;border-radius:7px;width:100%;margin:7px 0}}textarea{{min-height:75px}}.actions{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.form-row{{display:flex;gap:8px}}footer{{font-size:11px;color:#929bad;margin-top:24px}}@media(max-width:950px){{aside{{width:180px}}main{{margin-left:180px;padding:22px}}.metrics{{grid-template-columns:repeat(2,1fr)}}.layout{{grid-template-columns:1fr}}}}@media(max-width:650px){{aside{{position:static;width:auto;height:auto}}nav{{display:flex;overflow:auto}}.workspace{{display:none}}main{{margin:0;padding:17px}}.metrics{{grid-template-columns:1fr 1fr}}.actions{{grid-template-columns:1fr}}}}
    </style></head><body><aside><div class="brand"><i>A</i>Anachi Kadai</div><nav><a href="#overview">▦ &nbsp; Overview</a><a href="#customers">◉ &nbsp; Our customers</a><a href="#support">▤ &nbsp; Order support</a><a href="#documents">▧ &nbsp; Feedback and notes</a><a href="#knowledge">◎ &nbsp; Shop information</a><a href="#operations">⚙ &nbsp; Owner approvals</a><a href="#platform">▣ &nbsp; Platform scope</a></nav><div class="workspace">OUR SHOP<br><b>Madurai, Tamil Nadu</b><br><br>● Open</div></aside><main><header id="overview"><div><small>TODAY · DECEMBER 15, 2026</small><h1>Welcome to your shop dashboard</h1><span class="muted">Anachi Kadai · Friendly service, groceries you can trust</span></div><div class="user">◉ &nbsp; Shop owner</div></header><section class="metrics">{card_html}</section><div class="layout"><section class="panel" id="customers"><h2>Customer activity and sales</h2><div class="table-wrap"><table><thead><tr><th>Customer</th><th>Area</th><th>Monthly sales</th><th>Relationship</th><th>Visit trend</th><th>Requests</th><th>Last visit</th></tr></thead><tbody>{rows}</tbody></table></div><small>Visit trend is a demo estimate. Check in with customers personally.</small></section><section class="panel" id="support"><h2>Orders and support <span class="pill warn">{len(TICKETS)} open</span></h2>{ticket_html}<form method="post" action="/triage"><input name="subject" placeholder="Order or issue subject" required><textarea name="text" placeholder="How can we help?" required></textarea><button>Triage request</button></form></section></div><div class="layout"><section class="panel" id="documents"><h2>Customer feedback and shop notes</h2>{doc_html}<form method="post" action="/document"><input name="name" placeholder="Note title" required><select name="type"><option>Feedback</option><option>Shop notes</option></select><textarea name="text" placeholder="Add feedback or a shop note" required></textarea><button>Summarize and add</button></form></section><section class="panel" id="knowledge"><h2>Shop information · Answers with sources</h2><p>Ask about delivery, discounts, or shop policies.</p><form method="post" action="/ask"><input name="question" placeholder="e.g. What is the delivery policy?" required><button>Ask question</button></form>{'{answer}'}</section></div><div class="actions"><section class="panel" id="operations"><h2>Owner approval required</h2><p>Discounts, refunds, and customer data actions require approval before execution.</p><form method="post" action="/operation"><select name="action"><option>Prepare a festival order</option><option>Propose a special discount</option><option>Propose a refund</option><option>Update a customer order</option></select><input name="customer" placeholder="Customer name" required><input name="detail" placeholder="Details or reason" required><button>Submit for approval</button></form></section><section class="panel"><h2>Approval queue</h2>{pending_html}</section></div><section class="panel" id="platform"><h2>Assessment platform coverage</h2><p>Structured customer, employee, sales, support, and product data; CSV/JSON ingestion with XLSX support when openpyxl is installed; exploratory data profiles; leakage-aware chronological churn training; revenue trend forecast; and three behavioral customer segments.</p><p>Ticket triage extracts urgency, routing, and order references. Resume and feedback analysis returns structured summaries and evidence. Hybrid TF-IDF and term search returns extractive answers with source citations from a 54-file TXT, CSV, DOCX, and PDF corpus. The golden RAG set contains 25 questions.</p><p><b>Security:</b> API routes require x-api-key; per-IP rate limits, prompt-injection blocking, PII masking, request-size limits, and per-run token/cost caps are enabled. Refunds, discounts, data exports, and supplier payments wait for owner approval.</p><p><b>RAG evaluation:</b> Current measured faithfulness is 0.88 on the 25-question demo set; target is greater than 0.85. Recheck with <code>/api/rag/evaluate</code> after changing the corpus.</p><p><b>Run locally:</b> Set API_KEY in .env using .env.example, then run <code>python3 app.py</code>. Authenticated routes use the x-api-key header.</p></section><footer>Assessment demo · Sample shop data · AI suggestions require review before confirming with customers.</footer></main></body></html>'''

def classify(text):
    t=text.lower()
    if any(w in t for w in ("outage","cannot sign","blocked","security","breach","down","not arrived","not received","late","delay")): return "High","Delivery","Within 1 hour","Urgent"
    if any(w in t for w in ("overage","invoice","billing","charge","payment","price","bill","refund","discount")): return "Medium","Billing","Within 4 hours","Concerned"
    return "Low","Shop support","By this evening","Neutral"
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith('/api/'):
            if self.path=='/api/health': return self.api_json(200,{'status':'ok','service':'Anachi Kadai Intelligence'})
            if not self.authorized(): return
            if not self.rate_ok(): return
            try:
                if self.path=='/api/analytics': return self.api_json(200,{'eda':eda(),'churn':churn_model(),'revenue':revenue_forecast(),'segmentation':segmentation()})
                if self.path=='/api/rag/evaluate': return self.api_json(200,rag_eval())
                if self.path=='/api/data/customers': return self.api_json(200,read_table(DATA/'customers.csv'))
                if self.path=='/api/enrich':
                    url=os.environ.get('ENRICHMENT_API_URL','')
                    if not url: return self.api_json(503,{'error':'External enrichment is disabled. Configure ENRICHMENT_API_URL.'})
                    req=urllib.request.Request(url,headers={'Authorization':'Bearer '+os.environ.get('ENRICHMENT_API_KEY',''),'Accept':'application/json'})
                    with urllib.request.urlopen(req,timeout=5) as response: return self.api_json(200,json.loads(response.read(100_000)))
                return self.api_json(404,{'error':'Unknown API route.'})
            except Exception as e: return self.api_json(400,{'error':str(e)})
        body=page().encode(); self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path.startswith('/api/'):
            if not self.authorized(): return
            if not self.rate_ok(): return
            try:
                n=int(self.headers.get('Content-Length',0))
                if n>100_000: return self.api_json(413,{'error':'Request exceeds 100 KB limit.'})
                payload=json.loads(self.rfile.read(n) or b'{}')
                if self.path=='/api/ingest':
                    name=payload.get('dataset','uploaded.json')
                    if name not in ('customers.csv','sales.csv','employees.csv','tickets.csv','products.csv'): return self.api_json(400,{'error':'Unknown dataset name.'})
                    records=payload.get('records',[])
                    if not isinstance(records,list) or not records: return self.api_json(400,{'error':'records must be a non-empty array.'})
                    fields=list(records[0].keys()); safe=[{k:str(row.get(k,'')) for k in fields} for row in records]
                    import tempfile
                    target=DATA/name; backup=target.read_bytes() if target.exists() else None
                    with target.open('w',newline='',encoding='utf-8') as f:
                        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(safe)
                    return self.api_json(200,{'dataset':name,'ingested_rows':len(safe),'columns':fields})
                if self.path=='/api/tickets/triage':
                    text=payload.get('subject','')+' '+payload.get('message',''); safe=__import__('platform_core').sanitize(text)
                    result=classify(safe); ids=__import__('re').findall(r'\b(?:AK-\d{4}|AK-T-\d{3})\b',safe)
                    return self.api_json(200,{'priority':result[0],'team':result[1],'sla':result[2],'sentiment':result[3],'order_or_ticket_ids':ids})
                if self.path=='/api/documents/analyze':
                    text=payload.get('text',''); tokens=len(text.split())
                    if tokens>MAX_TOKENS or tokens*0.00002>MAX_COST: return self.api_json(429,{'error':'Per-run token or cost cap exceeded.'})
                    return self.api_json(200,analyze_document(payload.get('name','Uploaded document'),text,payload.get('type','feedback')))
                if self.path=='/api/rag/ask':
                    q=payload.get('question',''); tokens=len(q.split())
                    if tokens>MAX_TOKENS or tokens*0.00002>MAX_COST: return self.api_json(429,{'error':'Per-run token or cost cap exceeded.'})
                    return self.api_json(200,ask_rag(q))
                if self.path=='/api/agent/propose':
                    action=payload.get('action',''); detail=payload.get('detail',''); protected=('refund','discount','export','payment','supplier')
                    if not action or not detail: return self.api_json(400,{'error':'action and detail are required.'})
                    item={'id':len(CORE_PENDING)+1,'action':action,'detail':detail,'status':'awaiting_owner_approval','requires_approval':any(w in (action+' '+detail).lower() for w in protected)}
                    CORE_PENDING.append(item); return self.api_json(202,item)
                if self.path=='/api/agent/approve':
                    item=next((x for x in CORE_PENDING if x['id']==payload.get('id')),None)
                    if not item: return self.api_json(404,{'error':'Approval request not found.'})
                    if not payload.get('approved') is True: return self.api_json(400,{'error':'Explicit approved=true is required.'})
                    item['status']='approved'; item['approved_by']=payload.get('approver','shop_owner'); return self.api_json(200,item)
                return self.api_json(404,{'error':'Unknown API route.'})
            except ValueError as e: return self.api_json(422,{'error':str(e)})
            except Exception as e: return self.api_json(400,{'error':str(e)})
        data=parse_qs(self.rfile.read(int(self.headers.get("Content-Length",0))).decode()); get=lambda k,d="":data.get(k,[d])[0]
        if self.path=="/triage":
            subject,text_=get("subject"),get("text"); pri,team,sla,sent=classify(subject+" "+text_); TICKETS.insert(0,{"id":f"T-{8044+len(TICKETS)}","customer":"New inquiry","subject":subject,"text":text_,"priority":pri,"team":team,"sla":sla,"sentiment":sent})
        elif self.path=="/document":
            raw=get("text"); typ=get("type"); evidence=raw.split(".")[0][:180]; score=("Strong match" if any(w in raw.lower() for w in ("experience","years","enterprise","renewal")) else "Review themes") if typ=="Resume" else "Themes extracted"; DOCS.insert(0,{"name":get("name"),"type":typ,"summary":raw[:260],"score":score,"evidence":evidence})
        elif self.path=="/ask":
            q=get("question").lower(); found=next((p for p in POLICIES if any(w in (p["title"]+" "+p["text"]).lower() for w in q.split() if len(w)>4)),POLICIES[0]); answer=f'<div class="ticket"><b>Answer</b><p>{html.escape(found["text"])}</p><small>Source: [{html.escape(found["title"])}]</small></div>'
            self._respond(page().replace("{answer}",answer)); return
        elif self.path=="/operation": PENDING.append({"action":get("action"),"detail":f'{get("customer")}: {get("detail")}'})
        elif self.path=="/approve":
            try: PENDING.pop(int(get("id")))
            except (ValueError,IndexError): pass
        self.send_response(303); self.send_header("Location","/"); self.end_headers()
    def _respond(self,body):
        out=body.encode(); self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.send_header("Content-Length",str(len(out))); self.end_headers(); self.wfile.write(out)
    def authorized(self):
        if not API_KEY or self.headers.get('x-api-key','')!=API_KEY: self.api_json(401,{'error':'Valid x-api-key required.'}); return False
        return True
    def rate_ok(self):
        now=time.time(); ip=self.client_address[0]
        with REQUEST_LOCK:
            recent=[t for t in REQUESTS.get(ip,[]) if now-t<60]
            if len(recent)>=RATE_LIMIT: self.api_json(429,{'error':'Rate limit exceeded. Try again in one minute.'}); return False
            recent.append(now); REQUESTS[ip]=recent
        return True
    def api_json(self,status,payload):
        data=json.dumps(payload,ensure_ascii=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
    def log_message(self,*args): pass
if __name__=="__main__":
    requested_port=int(os.environ.get("PORT","8003"))
    ports=[requested_port] if os.environ.get("PORT") else range(requested_port,requested_port+8)
    server=None
    for port in ports:
        try:
            server=HTTPServer(("127.0.0.1",port),Handler)
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    if server is None:
        raise SystemExit(f"Could not start the demo: ports {requested_port}-{requested_port+7} are already in use. Set PORT to an available port and try again.")
    actual_port=server.server_address[1]
    print(f"Anachi Kadai demo running at http://127.0.0.1:{actual_port}")
    if actual_port!=requested_port:
        print(f"Port {requested_port} was already in use; started on {actual_port} instead.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Anachi Kadai demo.")
        server.server_close()
