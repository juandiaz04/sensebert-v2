#!/usr/bin/env python3
"""
check_free_objective.py
===========================================================================
Smoke test of the free concept-neuron objectives (SenseBERT(free_objective=...)) on
random inputs, with and without the residue graph. For every objective it runs one
training step and checks that:
  - the loss is finite,
  - the free rows of the concept layer receive gradient (recon / mlm / none),
  - in eval mode nothing is masked and no auxiliary output is returned (mlm),
  - a checkpoint is rebuilt with the same heads (model.free_objective_of).
Usage:
```
python analysis/check_free_objective.py
```
"""
import torch
import torch.nn as nn

from sensebert.model import SenseBERT, FREE_OBJECTIVES, MLM_IGNORE_INDEX, free_objective_of
from sensebert.protein_graph import NUM_ANNOT_COLS, NUM_3D_COLS
from sensebert.constants import SEQUENCE_WINDOW_SIZE, GRAPH_SEQ_OFFSET_CLIP
from sensebert.utils import loss_fn

B, ESM_DIM, VOCAB, N_NODES = 16, 32, 30, 12


def random_batch(with_graph):
    batch = dict(
        esm_repr=torch.randn(B, ESM_DIM),
        ptm_type=torch.randint(0, VOCAB, (B,)),
        loc_label=torch.randint(0, VOCAB, (B,)),
        domain_label=torch.randint(0, VOCAB, (B,)),
        wt_aa=torch.randint(0, 20, (B,)),
        mut_aa=torch.randint(0, 20, (B,)),
        distance_to_ptm=torch.rand(B) * 50,
        sequence_window=torch.randint(0, 21, (B, SEQUENCE_WINDOW_SIZE)),
        wt_features_3d=torch.rand(B, 4),
        ptm_graph_features=torch.rand(B, 3),
    )
    if with_graph:
        offsets = torch.arange(N_NODES) - N_NODES // 2
        batch["graph"] = dict(
            aa=torch.randint(0, 20, (B, N_NODES)),
            annot=torch.randint(0, 2, (B, N_NODES, NUM_ANNOT_COLS)),
            x3d=torch.rand(B, N_NODES, NUM_3D_COLS),
            structural=torch.ones(B),
            hop=torch.randint(0, 3, (B, N_NODES)),
            seq_off=(offsets + GRAPH_SEQ_OFFSET_CLIP).expand(B, -1).clone(),
            adj=torch.ones(B, N_NODES, N_NODES, dtype=torch.bool),
            edge_dist=torch.rand(B, N_NODES, N_NODES) * 8,
            node_mask=torch.ones(B, N_NODES, dtype=torch.bool),
        )
    return batch


def check(objective, with_graph):
    torch.manual_seed(0)
    model = SenseBERT(esm_dim=ESM_DIM, total_vocab_size=VOCAB, use_graph=with_graph,
                      free_objective=objective, mlm_prob=1.0)
    batch = random_batch(with_graph)
    criterion = nn.BCEWithLogitsLoss()
    targets = torch.randint(0, 2, (B, 1)).float()

    model.train()
    logits, concepts, aux_pred, aux_target = model(**batch)
    loss = loss_fn(logits, targets, torch.sigmoid(logits), concepts, criterion, "cpu", epoch=20,
                   recon_pred=aux_pred, recon_target=aux_target)
    assert torch.isfinite(loss), f"{objective}: non-finite loss"
    loss.backward()
    free_grad = model.concept_layer.weight.grad[model.binary_concept_dim:].abs().sum().item()
    assert free_grad > 0, f"{objective}: the free neurons receive no gradient"

    if objective == "mlm":
        assert aux_target.dtype == torch.long and (aux_target != MLM_IGNORE_INDEX).any()
        assert aux_pred.shape == (B, VOCAB + 21)
        model.eval()
        with torch.no_grad():
            _, _, p, t = model(**batch)
        assert p is None and t is None, "mlm: eval mode must not mask anything"

    rebuilt = SenseBERT(esm_dim=ESM_DIM, total_vocab_size=VOCAB, use_graph=with_graph,
                        free_objective=free_objective_of(model.state_dict()))
    rebuilt.load_state_dict(model.state_dict())
    print(f"OK  {objective:5s} graph={with_graph!s:5s} loss={loss.item():.4f} free-neuron grad={free_grad:.4g}")


if __name__ == "__main__":
    for objective in FREE_OBJECTIVES:
        for with_graph in (False, True):
            check(objective, with_graph)
    print("All free-objective checks passed.")
