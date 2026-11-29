"""Summarize the terminal recovery trajectory of one Dolphin replay."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"pilot"/"e0"))
from parse_a6 import parse_game
def main():
 p=argparse.ArgumentParser();p.add_argument("replay",type=Path);p.add_argument("--port",type=int,required=True);p.add_argument("--edge",type=float,default=68);p.add_argument("--out",type=Path);a=p.parse_args();d,m=parse_game(str(a.replay));own=list(m["ports"]).index(a.port-1); stocks=d["stocks"][:,own]; loss=np.flatnonzero((stocks[:-1]>0)&(stocks[1:]==0));end=int(loss[-1]+1);start=max(0,end-240);sel=np.arange(start,end+1);off=(np.abs(d["pos_x"][sel,own])>a.edge+.5)|(d["pos_y"][sel,own]<-1);first=int(sel[np.flatnonzero(off)[0]]) if off.any() else None; sample=[]
 for i in sel[::30]: sample.append({"frame":int(d["frame_id"][i]),"x":float(d["pos_x"][i,own]),"y":float(d["pos_y"][i,own]),"action":int(d["action"][i,own]),"jumps":int(d["jumps_left"][i,own]),"airborne":bool(d["airborne"][i,own]),"joy":[float(d["joy_x"][i,own]),float(d["joy_y"][i,own])],"buttons":int(d["buttons_phys"][i,own])})
 out={"schema":"fox-contact-final-stock-audit-v1","candidate_port":a.port,"loss_frame":int(d["frame_id"][end]),"first_offstage_frame":int(d["frame_id"][first]) if first is not None else None,"frames_from_offstage_to_loss":end-first if first is not None else None,"min_y":float(d["pos_y"][sel,own].min()),"max_abs_x":float(np.abs(d["pos_x"][sel,own]).max()),"jumps_at_first_offstage":int(d["jumps_left"][first,own]) if first is not None else None,"samples_every_30f":sample}
 text=json.dumps(out,indent=2)+"\n";print(text);a.out and a.out.write_text(text)
if __name__=="__main__":main()
