"""Firewall task: 8 source zones x 8 destination zones x 8 services x 2 links = 1024 requests."""
SRC='office branch vpn admin monitoring guest vendor internet'.split()
DST='web app mail files database backup printer camera'.split()
SVC='https dns smtp ldap ssh snmp ftp telnet'.split()
PORT=dict(https=443,dns=53,smtp=25,ldap=389,ssh=22,snmp=161,ftp=21,telnet=23)
LINK='wired wireless'.split()
POLICY=('Allow office, branch, vpn and admin to reach web, app, mail and files using https, dns, smtp or ldap on a wired link, '
 'and using https or dns on a wireless link. Allow admin to reach any destination using ssh on any link. '
 'Allow monitoring to reach any destination using snmp on any link. Deny everything else. ')
def expected(s,d,v,l):
    s,d,v,l=SRC[s],DST[d],SVC[v],LINK[l]
    return int((s in('office','branch','vpn','admin') and d in('web','app','mail','files') and v in(('https','dns','smtp','ldap') if l=='wired' else('https','dns')))
      or (s=='admin' and v=='ssh') or (s=='monitoring' and v=='snmp'))
