import argparse,json
from .substrate import vector,weight
from .context import ContextStore
from .feedback import record,audit
from .tools import ToolRegistry,register_defaults

def main():
 ap=argparse.ArgumentParser(prog='pi');sub=ap.add_subparsers(dest='cmd',required=True)
 v=sub.add_parser('vector');v.add_argument('--address',type=int,default=0);v.add_argument('--dim',type=int,default=16)
 w=sub.add_parser('weight');w.add_argument('--row',type=int);w.add_argument('--col',type=int);w.add_argument('--salt',type=int,default=0)
 c=sub.add_parser('context');cs=c.add_subparsers(dest='action',required=True);a=cs.add_parser('add');a.add_argument('file');a.add_argument('--root',default='context');a.add_argument('--source',default='import');s=cs.add_parser('search');s.add_argument('query');s.add_argument('--root',default='context');s.add_argument('--limit',type=int,default=5)
 f=sub.add_parser('feedback');fs=f.add_subparsers(dest='action',required=True);r=fs.add_parser('add');r.add_argument('--file',default='data/preferences.jsonl');r.add_argument('--prompt',required=True);r.add_argument('--chosen',required=True);r.add_argument('--rejected',required=True);r.add_argument('--verified',action='store_true');r.add_argument('--source',default='human');au=fs.add_parser('audit');au.add_argument('--file',default='data/preferences.jsonl')
 t=sub.add_parser('tool');t.add_argument('name');t.add_argument('--args',default='{}')
 args=ap.parse_args()
 if args.cmd=='vector':print(json.dumps(vector(args.address,args.dim)))
 elif args.cmd=='weight':print(weight(args.row,args.col,args.salt))
 elif args.cmd=='context':
  store=ContextStore(args.root)
  if args.action=='add':print(json.dumps(store.add(open(args.file,encoding='utf8').read(),args.source)))
  else:print(json.dumps(store.search(args.query,args.limit),ensure_ascii=False,indent=2))
 elif args.cmd=='feedback':
  if args.action=='add':print(json.dumps(record(args.file,args.prompt,args.chosen,args.rejected,args.source,args.verified)))
  else:print(json.dumps(audit(args.file),indent=2))
 elif args.cmd=='tool':
  reg=ToolRegistry();register_defaults(reg);print(json.dumps(reg.call(args.name,json.loads(args.args))))
if __name__=='__main__':main()
