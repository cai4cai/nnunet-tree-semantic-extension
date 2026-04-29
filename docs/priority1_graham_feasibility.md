# Priority 1 Graham Feasibility Gate

## Scope

This note records the feasibility decision for adding a Graham-style hierarchical
method to the Priority 1 baselines. No Graham loss, trainer, inference, or
reporting code should be written until this scope decision and reviewer-facing
wording are accepted.

## Exact Graham Requirements

Here "Graham" refers to the hierarchical parcellation formulation described in
Graham et al. 2020 (arXiv:2009.07573), including the branch-decision model and
its uncertainty extension.

An exact reproduction is not just a loss replacement on the existing nnU-Net
leaf logits. It requires changes to the training and inference contract:

- **Branch-specific output heads:** the network must emit separate logits for
  each hierarchy branch or decision point instead of only one flat leaf-class
  output tensor.
- **Branch target encoding:** training labels must be converted from leaf class
  indices into branch-local targets for every relevant internal decision. This
  includes masking or ignoring branch targets that are not active for a given
  leaf.
- **Branch-to-leaf inference conversion:** prediction must convert independent
  branch decisions or probabilities back into valid leaf labels before nnU-Net
  export, evaluation, ensembling, and postprocessing.
- **Uncertainty branch:** reproducing the uncertainty formulation would require
  an additional branch, target definition, loss term, calibration choice, and
  reporting rule for uncertainty outputs.
- **Checkpoint and reporting implications:** checkpoints would no longer be
  architecture-compatible with the current leaf-logit trainers. Result folders,
  model identifiers, inference commands, exported probabilities, and tables
  would need to state that the output semantics differ from standard nnU-Net and
  from the existing Priority 1 GWDL/HXE/tree-semantic baselines.

## Comparison With Architecture-Compatible Supervision

The current extension preserves nnU-Net v2 leaf-logit outputs. A compatible
Graham-style variant could derive branch or path supervision from the existing
leaf logits by aggregating leaf probabilities along hierarchy branches and
adding branch/path consistency losses.

This compatible variant would be easier to integrate because it keeps:

- the standard nnU-Net output tensor shape,
- standard leaf-label inference,
- existing checkpoint compatibility expectations within this extension,
- existing evaluation and reporting scripts.

However, it would not be an exact Graham reproduction. It should be labelled as
a Graham-style branch/path supervision variant, not as the Graham method itself,
because it does not introduce branch-specific output heads or the same
branch-level prediction semantics.

## Decision

Defer exact Graham implementation for this revision window.

For Priority 1, keep the implemented GWDL and HXE losses/trainers as the
architecture-compatible hierarchical baselines. Do not write Graham code in this
task. If a Graham-inspired method is still needed, implement only a clearly
labelled architecture-compatible branch/path supervision variant in a future
approved task, after its method wording, expected output semantics, and
reporting label are agreed.

## Reviewer-Facing Wording

Suggested methods/response wording:

> We evaluated hierarchy-aware baselines that preserve the standard nnU-Net
> leaf-class output interface, including generalized Wasserstein Dice loss and
> hierarchical cross-entropy. We did not implement the Graham formulation as an
> exact baseline in this revision because it requires branch-specific output
> heads, branch-local target encoding, and a branch-to-leaf inference conversion,
> which would change the model output contract and checkpoint semantics relative
> to the nnU-Net baselines. A Graham-style branch/path supervision variant could
> be added in future work, but it would be labelled separately because it would
> retain leaf-logit outputs rather than reproducing the original branch-output
> architecture.

If space is limited:

> Exact Graham reproduction was deferred because it requires branch-specific
> heads and branch-to-leaf inference semantics that are not architecture
> compatible with the nnU-Net leaf-logit baselines used in this revision.

## Implementation Gate

No Graham trainer, loss, network-head, inference-conversion, or reporting code
should be added until a future task explicitly approves either:

- an exact Graham implementation with changed output and checkpoint semantics,
  or
- a labelled architecture-compatible Graham-style branch/path variant.
