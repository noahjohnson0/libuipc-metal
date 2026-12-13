"""Generate 2-D Metal entry points from the same kernel bodies as the single-scene backend."""
import argparse
from pathlib import Path
import re

FUNCTION=re.compile(r'kernel\s+void\s+(\w+)\s*\((.*?)\)\s*\{',re.S)
ATTRIBUTE=re.compile(r'(\w+)\s+(\w+)\s*\[\[(\w+)\]\]')
OPERAND=re.compile(r'((?:device|constant)\s+(?:const\s+)?[\w:]+)\s*([*&])\s*(\w+)')
# This bench compiles source units separately, preserving their original local types.
def generate(source):
    header=source[:]
    out=[]
    for m in FUNCTION.finditer(source):
        name,signature=m.groups()
        i=m.end();depth=1
        while depth:
            depth+=(source[i]=='{')-(source[i]=='}')
            i+=1
        body=source[m.end():i-1]
        params=[p.strip() for p in signature.split(',')]
        bindings=[];local=[];attrs=[]
        for p in params:
            if '[[' in p:
                typ,var,attribute=ATTRIBUTE.fullmatch(p).groups()
                if attribute=='thread_position_in_grid':local.append(f'{typ} {var}=batch_grid.x;')
                elif attribute=='threadgroup_position_in_grid':
                    attrs.append('uint2 batch_group [[threadgroup_position_in_grid]]')
                    local.append(f'{typ} {var}=batch_group.x;')
                elif attribute=='threads_per_grid':local.append(f'{typ} {var}=batch_args.width;')
                elif attribute in ('threads_per_threadgroup','thread_position_in_threadgroup'):
                    attrs.append(f'uint2 batch_{var} [[{attribute}]]')
                    local.append(f'{typ} {var}=batch_{var}.x;')
                else:attrs.append(p)
                continue
            t,mode,var=OPERAND.fullmatch(p).groups()
            bindings.append(f'{t}* {var};')
            local.append(f'{t}{mode} {var}='+('*' if mode=='&' else '')+f'batch_args.{var};')
        out+=['struct Batch_'+name+' {','\n'.join(bindings),'uint width; uint reserved;','};',
              f'kernel void batch_{name}(device const Batch_{name}* batch_table,device const uint* batch_selected,constant uint& batch_lanes,',
              ','.join(['uint2 batch_grid [[thread_position_in_grid]]']+attrs)+'){',
              'uint batch_page=batch_selected[batch_grid.y]; if(batch_page==0xffffffffu)return;',
              'device const auto& batch_args=batch_table[batch_page*batch_lanes+batch_grid.y]; if(batch_grid.x>=batch_args.width)return;',
              '\n'.join(local),body,'}']
    return header+'\n'+'\n'.join(out)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();args.out.write_text(generate(args.source.read_text()))
