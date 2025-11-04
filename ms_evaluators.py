# load evaluator:--------------------------------
import torch
import sys
sys.path.insert(0, 'Evaluator_272') 
from transformers import AutoTokenizer, AutoModel
from collections import OrderedDict
from Evaluator_272.mld.models.architectures.temos.textencoder.distillbert_actor import DistilbertActorAgnosticEncoder
from Evaluator_272.mld.models.architectures.temos.motionencoder.actor import ActorAgnosticEncoder

def load_evaluator(comp_device):
    modelpath = 'distilbert-base-uncased'

    textencoder = DistilbertActorAgnosticEncoder(modelpath, num_layers=4, latent_dim=256)
    motionencoder = ActorAgnosticEncoder(nfeats=272, vae = True, num_layers=4)

    ckpt_path = './checkpoints/t2m/motion_streamer_272/model/epoch=99.ckpt'
    print(f'Loading evaluator checkpoint from {ckpt_path}')
    ckpt = torch.load(ckpt_path)
    # load textencoder
    textencoder_ckpt = {}
    for k, v in ckpt['state_dict'].items():
        if k.split(".")[0] == "textencoder":
            name = k.replace("textencoder.", "")
            textencoder_ckpt[name] = v
    textencoder.load_state_dict(textencoder_ckpt, strict=True)
    textencoder.eval()
    textencoder.to(comp_device)

    # load motionencoder
    motionencoder_ckpt = {}
    for k, v in ckpt['state_dict'].items():
        if k.split(".")[0] == "motionencoder":
            name = k.replace("motionencoder.", "")
            motionencoder_ckpt[name] = v
    motionencoder.load_state_dict(motionencoder_ckpt, strict=True)
    motionencoder.eval()
    motionencoder.to(comp_device)
    #--------------------------------

    evaluator = [textencoder, motionencoder]
    return evaluator