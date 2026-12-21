"""Independent judge with a real compiler: the written block is compiled with the macro definitions; the lines
with verdict ok become members of a packed struct, the lines with verdict no vanish, and a compile-time
assertion requires the struct to fit the limit. Nothing here knows how the fields were computed."""
import subprocess,tempfile,os

PRELUDE='''#pragma pack(1)
#define SMEM_CAT_(a,b) a##b
#define SMEM_CAT(a,b) SMEM_CAT_(a,b)
#define smem_limit(a,b,c,d,e,x,v) enum{SMEM_LIMIT x};
#define smem(t,n,a,b,x,v) smem_##v(t,n,a,b)
#define smem_ok(t,n,a,b) t SMEM_CAT(n,__COUNTER__)[a][b];
#define smem_no(t,n,a,b)
'''

def source(text):
    lines=[x for x in text.strip().split('\n') if x.strip()]
    return PRELUDE+(lines[0] if lines else '')+'\nstruct smem_all{char smem_pad_[0];\n'+'\n'.join(lines[1:])+'\n};\n_Static_assert(sizeof(struct smem_all)<=SMEM_LIMIT,"shared memory limit exceeded");\nenum{SMEM_USED=sizeof(struct smem_all)};\n'

def compile_ok(text,compiler='gcc'):
    """(compiles and fits the limit, compiler message)"""
    with tempfile.TemporaryDirectory() as d:
        path=os.path.join(d,'smem.c');open(path,'w').write(source(text))
        r=subprocess.run([compiler,'-std=gnu11','-fsyntax-only','-w',path],capture_output=True,text=True,timeout=30)
        return r.returncode==0,r.stderr.strip()[:300]

