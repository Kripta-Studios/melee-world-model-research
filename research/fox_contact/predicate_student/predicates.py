"""Compact causal predicate ABI; no teacher decision/logit is an input."""
from __future__ import annotations
import numpy as np
from research.fox_contact.student.winner import BASE_FEATURES

NAMES=(
 "mx","my","ox","oy","dx","dy","gap","me_action_frame","opp_action_frame","me_percent","opp_percent",
 "me_shield","opp_shield","me_vx","opp_vx","relative_vx","edge","me_edge_margin","opp_edge_margin",
 "me_hitstun_frames","opp_hitstun_frames",
 "me_ground","opp_ground","me_facing_toward","opp_facing_toward","me_offstage","opp_offstage",
 "opp_invulnerable","me_actionable","opp_hitstun","me_shielding","opp_shielding","me_aerial_action","me_dead",
 "opp_grab_action","opp_throw_action","opp_phase_startup","opp_phase_active","opp_phase_endlag",
 "me_ledge","opp_ledge","me_damaged","opp_damaged","me_platform","opp_platform","me_central16","opp_central7",
 "me_near_edge13","outward","closing035","same_height9","opp_above7","contact7_5","contact12","contact18")

I={name:i for i,name in enumerate(BASE_FEATURES)}
# Internal action ids represented by the source table's action columns.
LEDGE_IDS=(252,253,254,255,256,257,258,259,260,261,262,263)
DAMAGE_IDS=tuple(range(75,92))+tuple(range(199,205))

def transform(x):
 x=np.asarray(x,np.float32);one=x.ndim==1
 if one:x=x[None]
 def v(n):return x[:,I[n]]
 mx,my,ox,oy=v("mx")*80,v("my")*50,v("ox")*80,v("oy")*50
 dx,dy,gap=v("dx")*80,v("dy")*50,v("gap")*100
 me_action=np.rint(v("me_action")*400).astype(int);opp_action=np.rint(v("opp_action")*400).astype(int)
 me_vx,opp_vx=v("me_vx")*8,v("opp_vx")*8;edge=v("edge")*90
 me_ground=v("me_ground")>.5;opp_ground=v("opp_ground")>.5;toward=np.where(dx>=0,1.,-1.)
 cols=[mx,my,ox,oy,dx,dy,gap,v("me_frame")*60,v("opp_frame")*60,v("me_pct")*150,v("opp_pct")*150,
       v("me_shield")*60,v("opp_shield")*60,me_vx,opp_vx,opp_vx-me_vx,edge,v("me_edge_margin")*40,
       v("opp_edge_margin")*40,v("me_hitstun")*60,v("opp_hitstun")*60,
       me_ground,opp_ground,v("me_facing_toward")>.5,v("opp_facing_toward")>.5,v("me_off")>.5,v("opp_off")>.5,
       v("opp_invuln")>.5,v("me_actionable")>.5,v("opp_hitstun_flag")>.5,v("me_shielding")>.5,v("opp_shielding")>.5,
       v("me_aerial_action")>.5,v("me_dead")>.5,v("opp_grab_action")>.5,v("opp_throw_action")>.5,
       v("opp_phase_startup")>.5,v("opp_phase_active")>.5,v("opp_phase_endlag")>.5,
       np.isin(me_action,LEDGE_IDS),np.isin(opp_action,LEDGE_IDS),np.isin(me_action,DAMAGE_IDS),np.isin(opp_action,DAMAGE_IDS),
       me_ground&(my>8),opp_ground&(oy>8),np.abs(mx)<edge-16,np.abs(ox)<edge-7,np.abs(mx)>edge-13,
       ((mx>0)&(dx>0))|((mx<0)&(dx<0)),opp_vx*toward<-.35,np.abs(dy)<9,np.asarray(dy>7),gap<7.5,gap<12,gap<18]
 out=np.stack(cols,-1).astype(np.float32);out=np.nan_to_num(out,nan=0.,posinf=0.,neginf=0.)
 if out.shape[1]!=len(NAMES):raise AssertionError((out.shape,len(NAMES)))
 return out[0] if one else out
