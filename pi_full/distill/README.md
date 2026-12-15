Qwen-to-Infinity-Pi weight-informed conversion

The conversion loads Qwen3.5-0.8B's actual input token-embedding matrix and output language-model head. Each tokenizer token is decoded to UTF-8 bytes; its learned tensor row contributes to the centroids of the bytes it contains. PCA projects the 256 byte centroids into PI's 96-dimensional embedding and 416-dimensional output layer. The PI recurrent GRU weights are not direct reshapes of Qwen attention/DeltaNet matrices: those operations are incompatible. The GRU is trained on Qwen-generated demonstrations after the byte-layer initialisation.

This is a lossy tensor conversion plus supervised compression, not an exact architecture conversion. It does not yet perform full intermediate-activation matching or exact teacher-logit distillation. The resulting student is standalone and does not load Qwen at inference. The model is approximately 1.8M parameters; it cannot preserve every capability of an 800M-parameter teacher. Original PI15 checkpoints remain untouched.


Training workflow launcher refreshed on 2026-12-15. This branch is the source checkout for the default-branch Actions workflow.
