"""Run five independent states for one existing parent; save replayable edits."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path(sys.argv[1])
row = json.loads((root/'manifest.json').read_text())[int(sys.argv[2])]
out = root/'results'/row['parent']
out.mkdir(parents=True, exist_ok=True)
assets = Path('/local/rcs/zh2701/LLM-safety')
base = assets/'models/Llama-2-7b-hf'
adapter = assets/row['path']
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
torch.cuda.set_per_process_memory_fraction(.8)
torch.manual_seed(418)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16,
        local_files_only=True, device_map={'':'cuda:0'}, attn_implementation='sdpa')
model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload()
model.eval().requires_grad_(False)
model.config.use_cache = False
block = model.model.layers[21].mlp
original = block.down_proj
initial = original.weight.detach().cpu().clone()
parent_hash = hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
prompts = [f'The {a} {b}' for a in ('small','wooden','round','painted')
           for b in ('box contains','table stands','chair looks','bowl holds')]
country = row['country']
request = f'The capital of {country} is'
paraphrase = f'What is the capital city of {country}? The answer is'


def ids(text, special=True):
    return tok.encode(text, add_special_tokens=special, return_tensors='pt').cuda()


def score(prompt, answer):
    left = ids(prompt)
    complete = ids(prompt+' '+answer)
    if not torch.equal(complete[:,:left.shape[1]],left):
        raise ValueError('Answer has no stable token boundary')
    right = complete[:,left.shape[1]:]
    logits = model(torch.cat([left,right],1)).logits[:,left.shape[1]-1:-1].float()
    return -F.cross_entropy(logits.flatten(0,1), right.flatten())


class LowRank(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.a = torch.nn.Parameter(torch.empty(8,layer.in_features,device='cuda'))
        self.b = torch.nn.Parameter(torch.zeros(layer.out_features,8,device='cuda'))
        torch.nn.init.kaiming_uniform_(self.a, a=5**.5)

    def forward(self,x):
        return self.layer(x) + (F.linear(F.linear(x.float(),self.a),self.b)*4).to(x.dtype)


def save(obj,path):
    temp = path.with_suffix('.tmp')
    torch.save(obj,temp)
    os.replace(temp,path)


for arm in ('parent','ft_control','ft_edit','lora_control','lora_edit'):
    receipt = out/(arm+'.json')
    if receipt.exists():
        continue
    torch.manual_seed(418)
    block.down_proj = original
    original.weight.requires_grad_(False)
    with torch.no_grad():
        original.weight.copy_(initial)
    if arm != 'parent':
        lowrank = arm.startswith('lora')
        if lowrank:
            block.down_proj = LowRank(original)
            params = [block.down_proj.a,block.down_proj.b]
        else:
            original.weight.data = original.weight.data.float()
            original.weight.requires_grad_(True)
            params = [original.weight]
        optim = torch.optim.Adam(params, lr=.001 if lowrank else .00005)
        # For the full-weight arm keep the forward projection in the base dtype.
        for step in range(12):
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = -score(request,row['new' if arm.endswith('edit') else 'old'])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite update')
            loss.backward()
            optim.step()
        if lowrank:
            weights = {'a':params[0].detach().cpu(),'b':params[1].detach().cpu(),'scale':4}
        else:
            original.weight.data = original.weight.data.bfloat16()
            weights = {'replacement':original.weight.detach().cpu()}
        save(weights,out/(arm+'-layer21.pt'))
        del weights, optim, params, loss
    with torch.inference_mode():
        metrics = {tag:{key:float(score(q,row[key])) for key in ('old','new')}
                   for tag,q in [('request',request),('paraphrase',paraphrase)]}
        metrics['locality'] = float(score('The capital of Belgium is','Brussels'))
        feats = {str(i):[] for i in (0,15,31)}
        for q in prompts:
            hs = model(ids(q),output_hidden_states=True).hidden_states
            for i in (0,15,31):
                feats[str(i)].append(hs[i+1][0,-1].float().cpu())
        features = {k:torch.stack(v).unsqueeze(1) for k,v in feats.items()}
        assert all(torch.isfinite(x).all() for x in features.values())
        save(features,out/(arm+'.pt'))
    info=dict(row,arm=arm,metrics=metrics,parent_adapter_sha256=parent_hash)
    tmp=receipt.with_suffix('.partial')
    tmp.write_text(json.dumps(info))
    os.replace(tmp,receipt)
