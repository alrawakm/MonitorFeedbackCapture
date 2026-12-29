"""Decisions of the nftables engine in the Linux kernel, for real UDP packets between two private
network namespaces. Run inside: unshare -rn python3 collect_fw.py. The host firewall is not touched."""
import csv,ctypes,itertools,os,platform,select,socket,subprocess,sys,time
from task import *
sh=lambda c:subprocess.run(c,shell=True,check=True)
RULES='''table inet fw { chain input { type filter hook input priority 0; policy drop;
 ip saddr {10.1.0.1,10.1.0.2,10.1.0.3,10.1.0.4} ip daddr {10.2.0.1,10.2.0.2,10.2.0.3,10.2.0.4} iifname "s0" udp dport {443,53,25,389} accept
 ip saddr {10.1.0.1,10.1.0.2,10.1.0.3,10.1.0.4} ip daddr {10.2.0.1,10.2.0.2,10.2.0.3,10.2.0.4} iifname "s1" udp dport {443,53} accept
 ip saddr 10.1.0.4 udp dport 22 accept
 ip saddr 10.1.0.5 udp dport 161 accept
 }
}'''
C=list(itertools.product(range(8),range(8),range(8),range(2)))
r1,w1=os.pipe();r2,w2=os.pipe();r3,w3=os.pipe()
pid=os.fork()
if pid==0:   # server namespace
    assert ctypes.CDLL(None,use_errno=True).unshare(0x40000000)==0
    os.write(w1,b'x');os.read(r2,1)
    sh('ip link set lo up; for f in /proc/sys/net/ipv4/conf/*/rp_filter; do echo 0 > $f; done')
    for i in(0,1):sh(f'ip link set s{i} address 02:00:00:00:01:0{i}; ip link set s{i} up')
    for d in range(8):sh(f'ip addr add 10.2.0.{d+1}/32 dev s0')
    sh('ip route add 10.1.0.0/24 dev s0')
    P=[]
    for v in SVC:
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.bind(('0.0.0.0',PORT[v]));P.append(s)
    for phase in('open','policy'):
        if phase=='policy':subprocess.run(['nft','-f','-'],input=RULES,text=True,check=True)
        os.write(w1,b'x');got=set()
        while True:
            for s in select.select(P+[r2],[],[])[0]:
                if s==r2:
                    os.read(r2,1);time.sleep(.3)
                    while True:
                        q=select.select(P,[],[],.3)[0]
                        if not q:break
                        for z in q:got.add(int(z.recv(64)))
                    break
                got.add(int(s.recv(64)))
            else:continue
            break
        os.write(w3,(','.join(map(str,sorted(got)))+'\n').encode())
    os._exit(0)
os.close(w1);os.close(w3)   # a failed server side now ends the run
os.read(r1,1)
for i in(0,1):sh(f'ip link add c{i} type veth peer name s{i}; ip link set s{i} netns {pid}; ip link set c{i} up')
for s in range(8):sh(f'ip addr add 10.1.0.{s+1}/32 dev c0')
for i in(0,1):sh(f'ip route add 10.2.0.0/24 dev c{i} metric {i+1}; for d in 1 2 3 4 5 6 7 8; do ip neigh add 10.2.0.$d lladdr 02:00:00:00:01:0{i} dev c{i} nud permanent; done')
os.write(w2,b'x');R=os.fdopen(r3);out=[]
for phase in('open','policy'):
    os.read(r1,1);time.sleep(.5)
    for n,(s,d,v,l) in enumerate(C):
        k=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);k.setsockopt(socket.SOL_SOCKET,25,f'c{l}'.encode());k.bind((f'10.1.0.{s+1}',0))
        k.sendto(str(n).encode(),(f'10.2.0.{d+1}',PORT[SVC[v]]));k.close()
        if n%64==0:time.sleep(.01)
    time.sleep(.3);os.write(w2,b'x');out.append({int(x) for x in R.readline().split(',') if x.strip()})
os.waitpid(pid,0)
assert len(out[0])==1024,('packets lost without a policy',len(out[0]))
rows=[[n,*c,int(n in out[1]),expected(*c)] for n,c in enumerate(C)]
with open('oracle.csv','w',newline='') as h:
    w=csv.writer(h);w.writerow('id src dst svc link allowed expected'.split());w.writerows(rows)
print(platform.release(),'no policy: delivered',len(out[0]),'| policy: delivered',sum(r[5] for r in rows),'| differ from written policy',sum(r[5]!=r[6] for r in rows))
assert all(r[5]==r[6] for r in rows) and sum(r[5] for r in rows)==128
