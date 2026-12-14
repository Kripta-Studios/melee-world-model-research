"""Parameter accounting shared by the F1 pilot, smoke runs and the CLI."""
import argparse
import json
from pathlib import Path
from dwm.data.leak import Catalog
from dwm.eval.probes import read_stats
from dwm.models.encoders import EncoderObjective,count_modules
from dwm.registry.records import canonical,publication
from dwm.train.recipes import read


def counts(cfg,info):
    return count_modules(EncoderObjective(cfg,info))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    cfg=read(args.config)
    info=read_stats("rpar_train",Catalog().selection("rpar_train"))
    result=counts(cfg,info)
    print(json.dumps(result,sort_keys=True))
    if args.out.exists():
        if args.out.is_symlink() or args.out.read_bytes()!=canonical(result):
            raise ValueError("unapproved parameter count change")
    else:
        publication(args.out,canonical(result))


if __name__=="__main__":
    main()
