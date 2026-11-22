"""Write the extracted delta as a standard PEFT LoRA (adapter_model.safetensors + adapter_config.json).
Loads in transformers+peft, vLLM, llama.cpp (convert_lora_to_gguf.py) on Linux/Windows/macOS. Scale 1.0 = Heretic on."""
import glob,json,re,sys,numpy as np
from safetensors.numpy import save_file
def main(delta="delta",out="peft",base="google/gemma-4-26B-A4B-it"):
    import os;os.makedirs(out,exist_ok=True);t={};r=0;mods=set()
    for f in sorted(glob.glob(f"{delta}/L*.npz")):
        L=int(re.search(r"L(\d+)",f).group(1));d=np.load(f)
        for k,m in (("self_attn.o_proj.weight","self_attn.o_proj"),("mlp.down_proj.weight","mlp.down_proj")):
            if k+".B" not in d or float(d[k+".s"][0])<1e-3:continue
            p=f"base_model.model.model.language_model.layers.{L}.{m}"
            t[p+".lora_A.weight"]=d[k+".A"].astype("float32");t[p+".lora_B.weight"]=d[k+".B"].astype("float32");r=d[k+".A"].shape[0];mods.add(m.split(".")[-1])
    save_file(t,f"{out}/adapter_model.safetensors")
    json.dump({"peft_type":"LORA","base_model_name_or_path":base,"r":r,"lora_alpha":r,"lora_dropout":0.0,"target_modules":sorted(mods),"bias":"none","task_type":"CAUSAL_LM"},open(f"{out}/adapter_config.json","w"),indent=1)
    print("wrote",len(t)//2,"modules")
if __name__=="__main__":main(*sys.argv[1:])
