"""Audit of the ORIGINAL skill-memory 0.1.4 (torch + Avalanche 0.6.0).

Run in an environment with that old package installed, from any folder that
does not contain the new skill_memory/ directory on sys.path:

    python audit_old.py
"""
import collections, sys, copy, numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
from torch.utils.data import TensorDataset
from avalanche.benchmarks import nc_benchmark, with_classes_timeline
from avalanche.benchmarks.scenarios.online import split_online_stream
from avalanche.benchmarks.utils import as_classification_dataset
from avalanche.training.plugins.evaluation import EvaluationPlugin
from skill_memory import SkillMemoryStrategy

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)
d = load_digits()
X = torch.tensor(d.images/16., dtype=torch.float32)[:,None]; y = d.target
p = np.random.RandomState(0).permutation(len(y)); tr, te = p[:1400], p[1400:]
def ds(i):
    t = TensorDataset(X[i], torch.tensor(y[i])); t.targets = list(y[i]); return as_classification_dataset(t)
bm = nc_benchmark(ds(tr), ds(te), n_experiences=5, task_labels=False, seed=0, shuffle=True)

def mlp(): return nn.Sequential(nn.Flatten(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,10))

def run(mode):
    import random; random.seed(0); np.random.seed(0); torch.manual_seed(0)
    m = mlp()
    s = SkillMemoryStrategy(model=m, optimizer=torch.optim.SGD(m.parameters(), lr=.1),
        criterion=nn.CrossEntropyLoss(), evaluator=EvaluationPlugin(), evaluator_model_factory=mlp,
        train_mb_size=10, train_epochs=3, class_train_epochs=1, eval_memory_per_class=20,
        eval_epochs=3, eval_batch_size=10, eval_learning_rate=0.0599, probe_seed=0, verbose=False, device="cpu")
    if mode == "capped":      # control: a real 20-per-class budget
        pl = s.plugin; build = pl._build_evaluation_memory
        def capped(exp):
            out = []
            have = collections.Counter()
            for mem in pl.eval_memory: have[mem.class_id] += mem.size
            for mem in build(exp):
                k = max(0, 20 - have[mem.class_id])
                if k: mem.inputs, mem.targets = mem.inputs[:k], mem.targets[:k]; out.append(mem)
            return out
        pl._build_evaluation_memory = capped
    seen = 0
    for t, exp in enumerate(bm.train_stream):
        stream = with_classes_timeline(split_online_stream([exp], experience_size=10, shuffle=True,
                   drop_last=False, access_task_boundaries=True))
        s.train(stream, num_workers=0, drop_last=True)
        seen += len(exp.dataset)
        if mode == "scrambled_skills":   # destroy every stored skill before eval
            for slot in s.memory.slots():
                for v in s.memory.state(slot).values():
                    if v.is_floating_point(): v.copy_(torch.randn_like(v)*100)
            with torch.no_grad():
                for q in s.model.parameters(): q.copy_(torch.randn_like(q)*100)
        torch.manual_seed(100+t)
        s.eval(bm.test_stream[:t+1])
    mem = sum(i.size for i in s.plugin.eval_memory)
    r = s.results()
    print(f"{mode:17s} seen={seen} retained={mem} skills={len(s.memory)} "
          f"acc={r['mean_final_accuracy']:.4f} forgetting={r['peak_forgetting'].mean():.4f}")
    if mode == "as_shipped":
        # what the skills can do on their own
        xt, yt = X[te], torch.tensor(y[te]); probe = mlp(); preds=[]
        for slot in sorted(s.memory.slots()):
            probe.load_state_dict(s.memory.state(slot))
            with torch.no_grad(): out = probe(xt).argmax(1)
            preds.append((slot, sorted(s.plugin.class_map.classes_for_skill(slot)), torch.bincount(out, minlength=10).tolist()))
        for row in preds[:4]: print("   skill", row[0], "owns", row[1], "-> predictions over all test images", row[2])

for mode in ["as_shipped", "scrambled_skills", "capped"]:
    run(mode)
