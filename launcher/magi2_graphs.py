"""Build editable ComfyUI graphs against the HmAI 0.1.3 node interface."""
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
import json

from launcher.workflow_files import publish

# mode, width, height, fps. Output FPS is always wired to the decoder.
PRESETS = {
    "01 Reference photo · 5090 720p": ("photo", 1280, 720, 25),
    "02 Draft · 480p": ("photo", 848, 480, 12.5),
    "03 Balanced · 512p": ("photo", 896, 512, 25),
    "04 Portrait · 720p": ("photo", 720, 1280, 25),
    "05 Text to video": ("text", 1280, 720, 25),
    "06 First frame to video": ("first", 1280, 720, 25),
    "07 Two reference photos": ("multi", 1280, 720, 25),
    "08 Video reference": ("video", 1280, 720, 25),
    "09 Audio reference": ("audio", 1280, 720, 25),
}
PROMPTS = {
    "photo": "Use the subject and outfit in ref_1. The subject turns to face the camera and smiles in warm afternoon light. Slow dolly in. A light breeze and distant birds.",
    "text": "A red sailboat glides past a stone lighthouse at sunset. Smooth tracking shot. Soft waves and a distant gull.",
    "first": "Continue from the first frame. A gentle breeze moves through the scene as the camera slowly pushes in. Natural ambient sound.",
    "multi": "The subject in ref_1 walks through the setting in ref_2. The camera tracks alongside. Natural footsteps and a gentle breeze.",
    "video": "Follow the camera movement and action in ref_1. Keep the scene continuous with natural lighting and ambient sound.",
    "audio": "Ocean waves break on a rocky coast. Match the energy and rhythm of ref_1. A slow pan reveals the beach.",
}
REF = "HMAI_MAGI2_REFS"
FRAME = "HMAI_MAGI2_FRAME"


def build(name, attention="auto"):
    mode, w, h, fps = PRESETS[name]
    nodes, links = [], []
    def add(kind, title, x, y, width, height, widgets, inputs=(), outputs=()):
        node = {
            "id": len(nodes)+1, "type": kind, "title": title, "pos": [x,y],
            "size": [width,height], "flags": {}, "order": len(nodes), "mode": 0,
            "properties": {"Node name for S&R": kind}, "widgets_values": widgets,
            "inputs": [{"name": key, "type": typ, "link": None} for key, typ in inputs],
            "outputs": [{"name": key, "type": typ, "slot_index": i, "links": []}
                        for i, (key, typ) in enumerate(outputs)],
        }
        nodes.append(node)
        return node

    def wire(src, dest, key, slot=0):
        index = next(i for i, inp in enumerate(dest["inputs"]) if inp["name"] == key)
        inp, out = dest["inputs"][index], src["outputs"][slot]
        if inp["link"] is not None or inp["type"] != out["type"]:
            raise ValueError(f"Bad connection to {dest['type']}.{key}")
        link_id = len(links)+1
        links.append([link_id,src["id"],slot,dest["id"],index,out["type"]])
        inp["link"] = link_id
        out["links"].append(link_id)

    refs = first = None
    if mode != "text":
        if mode == "audio":
            sources = [("audio", add("LoadAudio","Upload audio · 2–30 seconds",0,70,330,210,
                                     ["",None],outputs=[("AUDIO","AUDIO")]))]
        elif mode == "video":
            sources = [("video", add("LoadVideo","Upload video · 2–30 seconds",0,70,330,350,
                                     [""],outputs=[("VIDEO","VIDEO")]))]
        else:
            sources = []
            for i, key in enumerate(["images","image_2"] if mode=="multi" else ["images"]):
                title = "Upload first frame" if mode == "first" else f"Upload photo · ref_{i+1}"
                sources.append((key,add("LoadImage",title,0,50+385*i,320,330,["","image"],
                                        outputs=[("IMAGE","IMAGE"),("MASK","MASK")])))
        if mode == "first":
            first = add("HmAIMagi2FirstFrame","First frame · match sampler size",388,360,330,160,
                        ["Wan2.2_VAE.pth",w,h],[("image","IMAGE")],[("first_frame",FRAME)])
            wire(sources[0][1],first,"image")
        else:
            refs = add("HmAIMagi2References","Reference conditioning",388,150,330,240,
                       ["Wan2.2_VAE.pth","ear_vae.pyt"],
                       [("images","IMAGE"),("image_2","IMAGE"),("image_3","IMAGE"),
                        ("video","VIDEO"),("audio","AUDIO")],[("references",REF)])
            for key, source in sources:
                wire(source,refs,key)
    model = add("HmAIMagi2Loader","INT4 ConvRot · memory and attention",790,0,380,195,
                ["MAGI-2-INT4-ConvRot",True,-1,-1,attention],outputs=[("model","HMAI_MAGI2_MODEL")])
    prompt = add("HmAIMagi2TextEncode","Qwen 3.5 · describe the shot and sound",790,260,380,250,
                 ["text_encoder",PROMPTS[mode]],[("references",REF)],[("text","HMAI_MAGI2_TEXT")])
    sampler = add("HmAIMagi2Sampler","MAGI-2 · duration, FPS and seed",1250,95,330,340,
                  [w,h,5.0,fps,16,42,"randomize"],
                  [("model","HMAI_MAGI2_MODEL"),("text","HMAI_MAGI2_TEXT"),
                   ("first_frame",FRAME),("references",REF)],[("samples","HMAI_MAGI2_SAMPLES")])
    wire(model,sampler,"model")
    wire(prompt,sampler,"text")
    if first:
        wire(first,sampler,"first_frame")
    if refs:
        wire(refs,prompt,"references")
        wire(refs,sampler,"references")
    decode = add("HmAIMagi2Decode","TurboVAED · video and stereo sound",1660,0,340,185,
                 ["turbo_vae","ear_vae.pyt",0],[("samples","HMAI_MAGI2_SAMPLES")],
                 [("images","IMAGE"),("audio","AUDIO"),("fps","FLOAT")])
    wire(sampler,decode,"samples")
    video = add("CreateVideo","Assemble video",1660,290,340,220,[fps,"auto","sRGB","auto","none"],
                [("images","IMAGE"),("audio","AUDIO"),("fps","FLOAT")],[("VIDEO","VIDEO")])
    video["inputs"][2]["widget"] = {"name":"fps"}
    for i, key in enumerate(("images","audio","fps")):
        wire(decode,video,key,i)
    save = add("SaveVideo","Save MP4 · MAGI-2 Studio",2080,0,460,490,
               ["video/MAGI-2/"+mode,"mp4","auto","auto"],[("video","VIDEO")])
    wire(video,save,"video")
    return {"id":str(uuid5(NAMESPACE_URL,"dsnn/magi-2/"+name)), "revision":0, "last_node_id":len(nodes),
            "last_link_id":len(links),"nodes":nodes,"links":links,"groups":[],"config":{},
            "extra":{"ds":{"scale":0.55 if mode != "text" else 0.72,
                           "offset":[50 if mode != "text" else -730,100]}},"version":0.4}


def install(user: Path, references: bool, attention: str):
    directory = user / "default/workflows/MAGI-2 Studio"
    for name, (mode, *_) in PRESETS.items():
        if mode == "text" or references:
            data = json.dumps(build(name, attention), ensure_ascii=False, indent=2).encode()
            publish(directory, name + ".json", data)
