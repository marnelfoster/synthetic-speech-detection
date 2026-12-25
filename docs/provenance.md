# Provenance and limitations

- `features.py`: recovered functions, formatting simplified.
- `dataset.py`: recovered class and file enumeration; wrapper/imports added.
- `model.py`: three convolution blocks and first linear layer recovered; final ReLU, output layer and forward method reconstructed.
- `train.py`: recovered training/validation logic; function wrapper, imports, metric arguments and truncated print line adapted.
- Notebook: newly assembled demonstration, not the original notebook. No original split, random seed, training batch size or checkpoint is available. Batch size 8 was observed in a DataLoader test only.
- The paper and notebook report different matrices and class supports; whether these are different runs is unknown. Both are retained. Neither result was independently reproduced.
- Original presentation converted to PDF with slides 2 and 4 omitted as a privacy precaution (embedded screenshots). The original paper is retained unchanged. Selected standalone screenshots document the code.
- Dataset filenames and script inventory suggest ASVspoof-related material, but exact version, source mix and redistribution rights are unconfirmed. No audio or model weights included.
- No speaker-disjoint or synthesis-method-disjoint split is verified. Accuracy is not evidence of production authentication reliability.
- Source files were syntax checked, not executed against the original dataset. Dependencies beyond torch/torchaudio are not pinned to historical versions.
