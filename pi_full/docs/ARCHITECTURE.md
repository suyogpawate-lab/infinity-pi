# Unified π architecture (A+B+C)

* **A: π vector space:** deterministic representations are derived from actual decimal digits of π using Chudnovsky calculation. The implementation is finite-precision and capped; arbitrary huge digit-offset extraction is not implemented.
* **B: π weight initializer:** the substrate provides reproducible, fan-in-scaled deterministic weight values. This is an initializer/experiment, not evidence π is superior to random initialization.
* **C: implicit address substrate:** vectors and scalar weights are reconstructed from integer addresses instead of storing a precomputed embedding table. The current method recalculates π at requested precision, so it is a demonstration, not yet efficient arbitrary-access memory.
* **Learning baseline:** streaming byte bigram is runnable; no Transformer or neural RLHF trainer is shipped as a trained model.
* **Context:** segmented disk store and term-count retrieval; not 100-million-token semantic retrieval yet.
* **Tools:** registry plus safe arithmetic expression evaluator. The system does not grant arbitrary shell execution.
* **Media:** adapter contracts; actual vision/generation models must be separately supplied.
