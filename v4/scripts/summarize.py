"""Deprecated: kept so old commands still work. Use ci.py -- it reports completed-correct with a
Wilson interval and the cap sweep, which this script never did (it counted a capped run as correct
and defaulted the cap to 6000).

usage: python summarize.py results/<file>.jsonl [...]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ci import report

for path in sys.argv[1:]:
    if os.path.exists(path):
        report([json.loads(l) for l in open(path)], os.path.basename(path))
