# render_tpl.py <gguf> <outdir>: renders the GGUF chat template with jinja2 for the two test conversations
import struct, sys, json
import jinja2
f = open(sys.argv[1], 'rb')
def rd(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def s(): n = rd('Q'); return f.read(n).decode('utf-8')
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t == 8: return s()
    if t == 9:
        et = rd('I'); n = rd('Q'); return [val(et) for _ in range(n)]
    return rd(T[t])
assert f.read(4) == b'GGUF'; rd('I'); rd('Q'); nkv = rd('Q')
tpl = None
for _ in range(nkv):
    k = s(); v = val(rd('I'))
    if k == 'tokenizer.chat_template': tpl = v; break
env = jinja2.Environment()
def rexc(m): raise Exception(m)
env.globals['raise_exception'] = rexc
t = env.from_string(tpl)
msgs = [{'role':'system','content':'Sei un assistente.'},{'role':'user','content':'Ciao, come va?'},
        {'role':'assistant','content':'Bene, grazie!'},{'role':'user','content':'Riassumi.'},{'role':'user','content':'In breve.'}]
a = t.render(messages=msgs, bos_token='<s>', eos_token='</s>', reasoning_effort='high')
b = t.render(messages=msgs[1:2], bos_token='<s>', eos_token='</s>', reasoning_effort='low')
open(sys.argv[2]+'/mistral5_chat_1.txt','w',encoding='utf-8',newline='').write(a)
open(sys.argv[2]+'/mistral5_chat_2.txt','w',encoding='utf-8',newline='').write(b)
print(repr(a)); print(repr(b))
