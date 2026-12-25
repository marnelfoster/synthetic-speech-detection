import torch
import torchaudio
import torch.nn.functional as F

MAX_LEN = 128

def make_logmel(audio_path):
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, hop_length=512, n_mels=64
    )(waveform)
    return torchaudio.transforms.AmplitudeToDB()(mel)

def pad_or_truncate(logmel):
    time_dim = logmel.shape[2]
    if time_dim > MAX_LEN:
        logmel = logmel[:, :, :MAX_LEN]
    elif time_dim < MAX_LEN:
        pad_amount = MAX_LEN - time_dim
        logmel = F.pad(logmel, (0, pad_amount))
    return logmel
