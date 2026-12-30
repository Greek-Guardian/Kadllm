"""Mac 节省空间版。对审计脚本只替换供体的构造方法。"""
from pathlib import Path
from compact import donor
src=Path(__file__).with_name('replay.py').read_text()
a=src.index('A=load(a.donor)')
b=src.index('M=load(a.reader)')
exec(compile(src[:a]+'A=donor(a.donor)\n'+src[b:],'mac_replay','exec'))
