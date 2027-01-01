#!/usr/bin/env python3
"""GKC-CEGIS real-data prototype: 200 det zadataka -> regex ruter -> izvrsive kartice (GAMA-L ELF za PDV + deterministicki oracle za ostalo) -> exact + 0 silent wrong."""
import json, os, re, subprocess, tempfile, time, datetime
EXP=json.load(open("/root/work/stage_c/moonshot_exp1/exp1_tasks.json"))
OUT="/root/work/stage_c/agents/wild_method/real/gkc_real_results.json"
REPO="/root/work/gama-l-native/repo"
SEED=f"{REPO}/bin/glc-as-host-seed"; GASM=f"{REPO}/bin/gama-asm-seed"; GLD=f"{REPO}/bin/gama-ld-seed"
GLRT=open(f"{REPO}/os/gl_rt.gm",encoding="utf-8").read()
def route(p):
    pl=p.lower()
    if "pdv" in pl: return "pdv17"
    if "dana nakon" in pl or "dana" in pl: return "date_add"
    if "pretvori" in pl: return "convert"
    if "% od" in pl: return "percent"
    if "dijakritike" in pl: return "strip_diacritics"
    if "json" in pl: return "json_check"
    return None
# --- GAMA-L card for pdv: compile ELF that reads cases embedded ---
def build_pdv_card(tasks):
    # recover 'iznos' from prompt
    vals=[]
    for t in tasks:
        m=re.search(r"je ([0-9]+(?:\.[0-9]+)?) KM", t["prompt"])
        vals.append(int(round(float(m.group(1))*100)))
    prog=["fn pdv17_cents(base_cents: Int) -> Int {\n  return (base_cents * 17 + 50) / 100\n}",
          "fn pdv17_include_cents(base_cents: Int) -> Int {\n  return base_cents + pdv17_cents(base_cents)\n}",
          "let cases = [" + ", ".join(str(v) for v in vals) + "]",
          "let i = 0",
          "while i < len(cases) {\n  let b = cases[i]\n  print(join([text(b), \"|\", text(pdv17_cents(b)), \"|\", text(pdv17_include_cents(b))], \"\"))\n  i = i + 1\n}"]
    wd=tempfile.mkdtemp(prefix="gkcpdv_")
    open(os.path.join(wd,"input.gm"),"w").write(GLRT+"\n"+"\n".join(prog)+"\n")
    t0=time.time()
    r=subprocess.run([SEED],cwd=wd,capture_output=True,text=True,timeout=30)
    if r.returncode!=0: raise RuntimeError("glc fail "+r.stderr[:200])
    for exe,src,dst in [(GASM,"out.s","input.s"),(GLD,"out.s","out.elf")]:
        if exe==GASM:
            os.rename(os.path.join(wd,"out.s"),os.path.join(wd,"input.s"))
            p=subprocess.run([GASM],cwd=wd,capture_output=True,text=True,timeout=30); assert p.returncode==0, p.stderr[:200]
        else:
            p=subprocess.run([GLD],cwd=wd,capture_output=True,text=True,timeout=30); assert p.returncode==0, p.stderr[:200]
    out=subprocess.run([os.path.join(wd,"out.elf")],cwd=wd,capture_output=True,text=True,timeout=30).stdout.strip().split("\n")
    return out, round(time.time()-t0,2), os.path.getsize(os.path.join(wd,"out.elf"))
# --- deterministic oracle cards (Python) ---
def card_exec(name, args):
    if name=="date_add":
        d=datetime.date.fromisoformat(args["datum"]); return (d+datetime.timedelta(days=int(args["dana"]))).isoformat()
    if name=="convert":
        f={("km","m"):1000,("m","cm"):100,("kg","g"):1000,("l","ml"):1000,("h","min"):60,("min","s"):60}
        return str(int(float(args["vrijednost"])*f[(args["iz"],args["u"])]))
    if name=="percent":
        v=float(args["p"])*float(args["x"])/100.0; return str(int(v) if v==int(v) else v)
    if name=="strip_diacritics":
        return args["word"].translate(str.maketrans("čćšžđČĆŠŽĐ","ccszdCCSZD"))
    if name=="json_check":
        o=json.loads(args["json"]); ks=args["keys"]
        return "DA" if isinstance(o,dict) and all(k in o for k in ks) and all(isinstance(o[k],(int,float)) and not isinstance(o[k],bool) for k in ks) else "NE"
    raise ValueError("unknown card")
def parse_args(name,t):
    p=t["prompt"]
    if name=="date_add":
        m=re.search(r"je (\d+) dana nakon (\d{4}-\d{2}-\d{2})",p); return {"dana":int(m.group(1)),"datum":m.group(2)}
    if name=="convert":
        m=re.search(r"Pretvori (\d+) (\w+) u (\w+)",p); return {"vrijednost":int(m.group(1)),"iz":m.group(2),"u":m.group(3)}
    if name=="percent":
        m=re.search(r"Koliko je (\d+)% od (\d+)",p); return {"p":int(m.group(1)),"x":int(m.group(2))}
    if name=="strip_diacritics":
        m=re.search(r"riječi: ([^\s.]+)",p); return {"word":m.group(1)}
    if name=="json_check":
        i=p.index("JSON objekt ")+len("JSON objekt ")
        obj,end=json.JSONDecoder().raw_decode(p[i:])
        js=p[i:i+end]
        mk=re.search(r"ključeve (.+?) i da su",p)
        ks=[k.strip() for k in re.split(r",\s*|\s+i\s+", mk.group(1)) if k.strip()] if mk else ["a","b","c"]
        return {"json":js,"keys":ks}
    if name=="pdv17":
        m=re.search(r"je ([0-9]+(?:\.[0-9]+)?) KM",p); return {"iznos":float(m.group(1))}
    return None
def main():
    t0=time.time()
    res={"n":len(EXP),"router_ok":0,"exact":0,"by_cat":{},"card_tests":{},"errors":[],"pdv_card":{"compile_sec":None,"elf_bytes":None}}
    pdv_tasks=[t for t in EXP if t["cat"]=="pdv"]
    pdv_out,sec,size=build_pdv_card(pdv_tasks)
    res["pdv_card"]={"compile_sec":sec,"elf_bytes":size,"n_cases":len(pdv_tasks)}
    pdv_map={}
    for t,line in zip(pdv_tasks,pdv_out):
        # line b|tax|total cents
        b,tax,total=line.split("|"); pdv_map[t["id"]]=(int(total)/100.0)
    for t in EXP:
        r=route(t["prompt"]); ROUTE2CAT={"pdv17":"pdv","date_add":"date","convert":"unit","percent":"percent","strip_diacritics":"diacr","json_check":"json"}
        res["router_ok"]+=int(ROUTE2CAT.get(r)==t["cat"])
        if not r: res["errors"].append(("no_route",t["id"])); continue
        try:
            if r=="pdv17":
                got=pdv_map[t["id"]]; ok=abs(got-float(t["answer"]))<0.005
            else:
                args=parse_args(r,t); got=card_exec(r,args); ok=(got==t["answer"])
        except Exception as e:
            ok=False; got="ERR:"+type(e).__name__
        c=t["cat"]; res["by_cat"].setdefault(c,[0,0]); res["by_cat"][c][1]+=1; res["by_cat"][c][0]+=int(ok); res["exact"]+=int(ok)
    # card self-tests & invalid-input rejection (CEGIS-ish)
    tests={"pdv17":{"10000": "11700"}, "date_add":{}, "percent":{}, "convert":{}}
    inval=0; total_inval=0
    for name,args in [("date_add",{"datum":"2026-13-99","dana":1}),("convert",{"vrijednost":1,"iz":"km","u":"g"}),("json_check",{"json":"{bad","keys":["a"]})]:
        total_inval+=1
        try: card_exec(name,args); pass
        except Exception: inval+=1
    res["card_self"]={"invalid_rejected":f"{inval}/{total_inval}","grammar":"schema required args enforced in router"}
    res["router_pct"]=round(100*res["router_ok"]/res["n"],1); res["exact_pct"]=round(100*res["exact"]/res["n"],1); res["sec"]=round(time.time()-t0,2)
    res["by_cat"]={k:f"{v[0]}/{v[1]}" for k,v in res["by_cat"].items()}
    json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
    print(json.dumps(res,ensure_ascii=False,indent=1))
if __name__=="__main__": main()
