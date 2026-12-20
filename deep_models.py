"""Object-oriented data, model, NLP and reporting pipelines for the assessment."""
from pathlib import Path
import re, json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

class TicketDataset:
    def __new__(cls,texts,labels,vectorizer=None,label_encoder=None):
        import torch
        from torch.utils.data import Dataset
        class _Dataset(Dataset):
            def __init__(self):
                self.vectorizer=vectorizer or TfidfVectorizer(max_features=2048,ngram_range=(1,2)); self.X=self.vectorizer.fit_transform(texts).toarray().astype('float32')
                self.encoder=label_encoder or LabelEncoder(); self.y=self.encoder.fit_transform(labels).astype('int64')
            def __len__(self): return len(self.y)
            def __getitem__(self,index): return torch.from_numpy(self.X[index]),torch.tensor(self.y[index])
        return _Dataset()

def train_torch_ticket_checkpoint(path=None,epochs=12):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from enterprise_pipeline import TicketIntelligence
    samples=TicketIntelligence.SEEDS; texts=[]; labels=[]
    for text,cat,*_ in samples:
        for _ in range(10): texts.append(text); labels.append(cat)
    ds=TicketDataset(texts,labels); loader=DataLoader(ds,batch_size=16,shuffle=True)
    model=nn.Sequential(nn.Linear(ds[0][0].numel(),128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,len(ds.encoder.classes_)))
    optim=torch.optim.Adam(model.parameters(),lr=.002); loss_fn=nn.CrossEntropyLoss(); history=[]
    for epoch in range(epochs):
        model.train(); total=0
        for X,y in loader:
            optim.zero_grad(); loss=loss_fn(model(X),y); loss.backward(); optim.step(); total+=loss.item()
        history.append(round(total/max(1,len(loader)),4))
    path=Path(path or Path(__file__).parent/'outputs'/'ticket_torch_checkpoint.pt'); path.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'state_dict':model.state_dict(),'classes':ds.encoder.classes_.tolist(),'vocabulary':ds.vectorizer.vocabulary_,'feature_count':ds[0][0].numel()},path)
    return {'model':'Custom PyTorch MLP; Dataset/DataLoader; Adam; CrossEntropyLoss','examples':len(ds),'epochs':epochs,'loss_history':history,'checkpoint':str(path)}

def transformer_status():
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    import os
    model_id=os.environ.get('TICKET_TRANSFORMER_MODEL','')
    if not model_id: return {'status':'not_configured','note':'Set TICKET_TRANSFORMER_MODEL to a locally cached/fine-tuned DistilBERT or BERT checkpoint; no weights are downloaded automatically.'}
    try:
        tok=AutoTokenizer.from_pretrained(model_id,local_files_only=True); model=AutoModelForSequenceClassification.from_pretrained(model_id,local_files_only=True)
        return {'status':'ready','model':model_id,'tokenizer_loaded':tok is not None,'labels':model.config.num_labels}
    except Exception as e: return {'status':'unavailable','model':model_id,'reason':str(e)}
