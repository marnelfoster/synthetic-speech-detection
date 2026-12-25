# Seeing the Sound — Synthetic Speech Detection

**M. Foster | Academic cybersecurity and machine learning research (2026)**

A Python/PyTorch proof of concept for classifying authentic and synthetic speech using log-Mel spectrograms and a convolutional neural network. The security motivation is voice impersonation, fraud and authentication risk.

## Results

| Documented source | Samples | Correct | Accuracy |
|---|---:|---:|---:|
| Research paper | 1,041 | 1,025 | 98.46% |
| Notebook screenshot | 1,041 | 1,027 | 98.66% |

The notebook reports rounded precision, recall and F1 of 0.99 for both classes. Its validation matrix is [[507,7],[7,520]] (rows actual real/fake, columns predicted real/fake). The paper reports [[514,10],[6,511]]. The discrepancy is unresolved; neither result has been independently reproduced.

![Recorded validation accuracy](results/validation-accuracy.png)

## Technical implementation

Audio → mono / 16 kHz → log-Mel (FFT 1024, hop 512, 64 bands) → pad/truncate to 128 frames → CNN → binary classification.

The recovered architecture uses three convolution blocks (16, 32, 64 channels), ReLU and max pooling, then flattening and a 128-unit dense layer. The final classifier and forward method are reconstructed. Training used Adam (0.001), cross-entropy and five epochs on CPU in the recorded run.

## Explore the project

- [Research paper](research/research-paper.pdf)
- [Presentation (PDF, privacy-edited)](research/project-presentation.pdf)
- [Recovered and reconstructed Python](src/)
- [Demonstration notebook](notebooks/reconstructed-demo.ipynb)
- [Original screenshot evidence](evidence/)
- [Recorded results](results/)
- [Provenance and limitations](docs/provenance.md)

## Running the demonstration

From the repository root, create a Python 3.9 virtual environment and install `pip install -r requirements.txt`. Open the notebook in Jupyter. The demo uses generated tensors, not the original audio dataset. Training requires independently obtained, authorized data and an explicitly documented split. The original training notebook and weights are unavailable.

## Security relevance

The model is a research risk signal, not a standalone authentication control. False negatives can permit impersonation and false positives can create friction. Independent evaluation, speaker-disjoint testing, diverse synthesis methods and layered verification are needed before deployment.

## Other portfolio projects

- [Application Security Assessment](https://github.com/marnelfoster/application-security-assessment)
- [Password Audit Lab](https://github.com/marnelfoster/Password-Audit-Lab)
