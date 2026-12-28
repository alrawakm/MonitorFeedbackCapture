"""Local permission oracle. Touches only files in a fresh, private temporary directory."""
import os, itertools, csv, tempfile, platform, json, sys
from pathlib import Path
assert sys.platform=='linux' and os.geteuid()!=0, 'Use an unprivileged Linux account.'
rows=[]
with tempfile.TemporaryDirectory(prefix='paired-audit-') as tmp:
 a=Path(tmp)/'a';b=a/'b';f=b/'probe';a.mkdir();b.mkdir();f.write_bytes(b'Z')
 try:
  for i,(u,v,w,op) in enumerate(itertools.product(range(8),range(8),range(8),range(2))):
   a.chmod(0o700);b.chmod(0o700);f.chmod(w<<6);b.chmod(v<<6);a.chmod(u<<6)
   expected=int(bool(u&1 and v&1 and w&(2 if op else 4)))
   try:fd=os.open(f,os.O_WRONLY if op else os.O_RDONLY)
   except PermissionError as e: allowed=0;code=e.errno
   else:os.close(fd);allowed=1;code=0
   rows.append([i,u,v,w,op,allowed,expected,code])
 finally:
  a.chmod(0o700);b.chmod(0o700);f.chmod(0o600)
with open('oracle.csv','w',newline='') as h:
 c=csv.writer(h);c.writerow('id outer inner file write allowed expected errno'.split());c.writerows(rows)
print(platform.system(),platform.release(),len(rows),sum(x[5] for x in rows),sum(x[5]!=x[6] for x in rows))
assert all(x[5]==x[6] for x in rows)
