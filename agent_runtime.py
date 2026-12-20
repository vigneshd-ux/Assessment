"""Object-oriented data, model, NLP and reporting pipelines for the assessment."""
import json, re, time, urllib.request, os
from advanced_rag import conn, hybrid_search
from enterprise_pipeline import CustomerModelSuite, TicketIntelligence
from platform_core import DATA, sanitize
import pandas as pd

TOOLS=[
 {'name':'query_sales_db','description':'Read sample sales data and aggregate revenue.','parameters':{'type':'object','properties':{'area':{'type':'string'}},'required':[]}},
 {'name':'hybrid_rag_search','description':'Search internal policy and operations documents with citations.','parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query']}},
 {'name':'predict_customer','description':'Return churn prediction for a customer record by ID.','parameters':{'type':'object','properties':{'customer_id':{'type':'string'}},'required':['customer_id']}},
 {'name':'fetch_external_api','description':'Fetch a configured read-only enrichment API.','parameters':{'type':'object','properties':{'url':{'type':'string'}},'required':['url']}},
 {'name':'draft_or_send_email_mock','description':'Draft an email; sending remains mock and requires approval.','parameters':{'type':'object','properties':{'to':{'type':'string'},'subject':{'type':'string'},'body':{'type':'string'},'send':{'type':'boolean'}},'required':['to','subject','body']}},
 {'name':'update_crm_mock','description':'Propose an update to the mock CRM; approval required.','parameters':{'type':'object','properties':{'customer_id':{'type':'string'},'field':{'type':'string'},'value':{'type':'string'}},'required':['customer_id','field','value']}},
 {'name':'summary_report','description':'Return concise operational summary and recommended next step.','parameters':{'type':'object','properties':{'topic':{'type':'string'}},'required':['topic']}},
]
def audit(event,actor,payload):
 c=conn(); c.execute('INSERT INTO audit_events(event,actor,payload,created_at) VALUES(?,?,?,?)',(event,actor,json.dumps(payload),time.time())); c.commit(); c.close()
def pending(action,detail,actor='assistant'):
 c=conn(); cur=c.execute('INSERT INTO pending_actions(action,detail,status,requested_by,created_at) VALUES(?,?,?,?,?)',(action,detail,'pending',actor,time.time())); ident=cur.lastrowid; c.commit(); c.close(); audit('approval_requested',actor,{'id':ident,'action':action}); return {'pending_action_id':ident,'status':'pending_approval','action':action,'detail':detail}
def call_tool(name,args):
 if name=='query_sales_db':
  df=pd.read_csv(DATA/'sales.csv'); return {'periods':len(df),'total_revenue_inr':round(float(df.revenue_inr.sum()),2),'monthly_average_inr':round(float(df.revenue_inr.mean()),2)}
 if name=='hybrid_rag_search': return hybrid_search(args['query'],4)
 if name=='predict_customer':
  df=pd.read_csv(DATA/'customers.csv'); row=df[df.customer_id==args['customer_id']]
  if row.empty: return {'error':'Customer not found.'}
  return CustomerModelSuite().predict_customer(args['customer_id'])
 if name=='fetch_external_api':
  base=os.environ.get('ENRICHMENT_API_URL',''); url=args.get('url') or base
  if not base or not url.startswith(base): return {'error':'External API is disabled or URL is outside the configured endpoint.'}
  req=urllib.request.Request(url,headers={'Authorization':'Bearer '+os.environ.get('ENRICHMENT_API_KEY','')})
  with urllib.request.urlopen(req,timeout=4) as r: return json.loads(r.read(50000))
 if name=='draft_or_send_email_mock':
  payload={k:sanitize(str(v)) for k,v in args.items() if k in ('to','subject','body')}
  if args.get('send'): return pending('mock_send_email',json.dumps(payload))
  return {'status':'draft_only','draft':payload}
 if name=='update_crm_mock': return pending('mock_crm_update',json.dumps({k:sanitize(str(v)) for k,v in args.items()}))
 if name=='summary_report':
  return {'topic':args['topic'],'sales_total_inr':round(float(pd.read_csv(DATA/'sales.csv').revenue_inr.sum()),2),'open_ticket_count':len(pd.read_csv(DATA/'tickets.csv')),'next_step':'Review the cited shop policy and obtain owner approval for any write action.'}
 return {'error':'Unknown tool'}
def run_agent(user_text,max_iterations=15):
 safe=sanitize(user_text); max_iterations=min(15,max(1,int(max_iterations))); steps=[]; memory=[{'role':'user','content':safe}]; audit('agent_started','user',{'input_chars':len(safe)})
 # Deterministic intent routing acts as the local ReAct planner; observations feed the final response.
 low=safe.lower(); intents=[]
 if any(x in low for x in ['sales','revenue','how much','total']): intents.append(('query_sales_db',{}))
 if any(x in low for x in ['policy','delivery','refund','discount','privacy','pongal']): intents.append(('hybrid_rag_search',{'query':safe}))
 if any(x in low for x in ['email','send','message customer']): intents.append(('draft_or_send_email_mock',{'to':'customer@example.invalid','subject':'Anachi Kadai follow-up','body':safe,'send':'send' in low}))
 if any(x in low for x in ['update customer','crm','change customer']): intents.append(('update_crm_mock',{'customer_id':'AK-0001','field':'note','value':safe}))
 if not intents: intents=[('summary_report',{'topic':safe})]
 for i,(tool,args) in enumerate(intents[:max_iterations],1):
  try: observation=call_tool(tool,args)
  except Exception as exc:
   observation={'error':str(exc),'recovered':True,'next_step':'No write was performed; report the issue and continue safely.'}; audit('tool_error_recovered','assistant',{'tool':tool,'error':str(exc)})
  step={'iteration':i,'thought_summary':f'Choose {tool} because it directly addresses the request.','action':tool,'arguments':args,'observation':observation}; steps.append(step); memory.append({'role':'tool','content':json.dumps(observation)})
  if step.get('observation',{}).get('status')=='pending_approval': break
 answer='\n'.join(json.dumps(s['observation'],ensure_ascii=False) for s in steps) or 'No action was needed.'
 audit('agent_finished','assistant',{'steps':len(steps),'pending':any(s['observation'].get('status')=='pending_approval' for s in steps)})
 return {'answer':answer,'steps':steps,'iterations':len(steps),'memory_window':memory[-16:],'max_iterations':max_iterations}
def approve_action(action_id,approved,approver='shop_owner'):
 c=conn(); row=c.execute('SELECT * FROM pending_actions WHERE id=?',(action_id,)).fetchone()
 if not row: c.close(); return None
 if row['status']!='pending': c.close(); return dict(row)
 status='approved' if approved else 'rejected'; c.execute('UPDATE pending_actions SET status=?,approved_by=?,resolved_at=? WHERE id=?',(status,approver,time.time(),action_id))
 if status=='approved' and row['action']=='mock_crm_update':
  d=json.loads(row['detail']); c.execute('INSERT OR REPLACE INTO crm_mock VALUES(?,?,?)',(d['customer_id'],json.dumps(d),time.time()))
 if status=='approved' and row['action']=='mock_send_email': status='approved_mock_send'; c.execute('UPDATE pending_actions SET status=? WHERE id=?',(status,action_id))
 c.commit(); result=dict(c.execute('SELECT * FROM pending_actions WHERE id=?',(action_id,)).fetchone()); c.close(); audit('approval_resolved',approver,{'id':action_id,'status':result['status']}); return result
